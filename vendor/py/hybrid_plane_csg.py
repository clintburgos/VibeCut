"""Hybrid analytical millimeter vector CSG + 16-ppm SDF organic silhouette engine."""
from __future__ import annotations

import io
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
import resvg_py
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter
from shapely import set_precision
from shapely.affinity import rotate as shp_rotate, scale as shp_scale, translate as shp_translate
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from contracts import (
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    MM_PER_PT,
    PT_PER_MM,
    snap_to_joy_xtra_pen_hex,
)
from .audit_manufacturing_v7 import IDENTITY_MAT
from .cardstock_r13_core import orient_geom_opposite_winding
from .contour_lattices import synthesize_contour_lattice_overlay
from .geom_ops import _keep_largest_cc
from .layered_text_welder_v2 import (
    _render_clean_text_mask,
    extract_placement_guide_polylines,
)
from .r19_core import (
    hershey_text_to_polylines,
)
from .svg_drag_blade_hardener import (
    _audit_rings_spatial_pinches,
    _check_sheet_ring_tears,
    _find_local_void_merges,
    _harden_subpath,
    _measure_primitive_subpath_hazards,
    _parse_svg_subpath_primitives_mm,
    _rasterize_rings_xor,
    _sample_subpaths_mm,
)

_BEZIER_CIRCLE_K = 0.5522847498307936
_CONFETTI_MIN_HOLE_AREA_MM2 = 3.0
_CONFETTI_MIN_INSCRIBED_MM = 0.80
_PINHOLE_MIN_AREA_MM2 = 1.80
_PINHOLE_MAX_AREA_MM2 = 3.80
_PINHOLE_MIN_DIAM_MM = 1.50
_PINHOLE_MAX_DIAM_MM = 2.15
_PINHOLE_MIN_CIRC = 0.80
_PINHOLE_MAX_CORNER_DIST_MM = 8.5


def _de_casteljau_half_mm(
    p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray
) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]]:
    """Exact de Casteljau subdivision of cubic Bezier (p0,p1,p2,p3) at t=0.5."""
    q0 = 0.5 * (p0 + p1)
    q1 = 0.5 * (p1 + p2)
    q2 = 0.5 * (p2 + p3)
    r0 = 0.5 * (q0 + q1)
    r1 = 0.5 * (q1 + q2)
    s = 0.5 * (r0 + r1)
    return (q0, r0, s), (r1, q2)


def _cmd_arc_len_mm(p0: np.ndarray, op: str, args: Tuple[float, ...]) -> float:
    if op == "L":
        return float(np.linalg.norm(np.array([args[0], args[1]], dtype=np.float64) - p0))
    return _cubic_arc_len_mm(
        p0,
        np.array([args[0], args[1]], dtype=np.float64),
        np.array([args[2], args[3]], dtype=np.float64),
        np.array([args[4], args[5]], dtype=np.float64),
        steps=8,
    )


def _cmd_point_at_arc_dist_mm(
    p0: np.ndarray, op: str, args: Tuple[float, ...], dist_mm: float, from_start: bool
) -> np.ndarray:
    """Sample point at arc distance dist_mm from start (or end) of an L/C command in mm."""
    if op == "L":
        p1 = np.array([args[0], args[1]], dtype=np.float64)
        v = p1 - p0
        L = float(np.linalg.norm(v))
        if L <= 1e-9:
            return p0.copy()
        alpha = min(1.0, max(0.0, float(dist_mm) / L))
        return (p0 + alpha * v) if from_start else (p1 - alpha * v)
    p1 = np.array([args[0], args[1]], dtype=np.float64)
    p2 = np.array([args[2], args[3]], dtype=np.float64)
    p3 = np.array([args[4], args[5]], dtype=np.float64)
    u = np.linspace(0.0, 1.0, 17)
    pts = _eval_cubic_np(p0, p1, p2, p3, u)
    if not from_start:
        pts = pts[::-1]
    acc = 0.0
    for k in range(len(pts) - 1):
        d = float(np.linalg.norm(pts[k + 1] - pts[k]))
        if acc + d >= float(dist_mm) and d > 1e-9:
            a = (float(dist_mm) - acc) / d
            return pts[k] + a * (pts[k + 1] - pts[k])
        acc += d
    return pts[-1]


def _straight_cubic_cmd_mm(
    p0: Tuple[float, float], p3: Tuple[float, float]
) -> Tuple[str, Tuple[float, ...]]:
    """Emit an exact collinear cubic Bezier along p0 -> p3 (100% straight, preserves mid-edge seam across hardener)."""
    x0, y0 = float(p0[0]), float(p0[1])
    x3, y3 = float(p3[0]), float(p3[1])
    dx = x3 - x0
    dy = y3 - y0
    return (
        "C",
        (
            x0 + dx / 3.0,
            y0 + dy / 3.0,
            x0 + 2.0 * dx / 3.0,
            y0 + 2.0 * dy / 3.0,
            x3,
            y3,
        ),
    )


def _relocate_closed_ring_seam_mm(
    start_pt: np.ndarray,
    cmds_mm: List[Tuple[str, Tuple[float, ...]]],
) -> Tuple[np.ndarray, List[Tuple[str, Tuple[float, ...]]]]:
    """Rotate/split closed mm command list so M..Z seam sits on midpoint of longest flat/low-curvature segment (>= 150 deg)."""
    n = len(cmds_mm)
    if n == 0:
        return start_pt, cmds_mm
    has_cubic = any(op == "C" for op, _ in cmds_mm)
    starts: List[np.ndarray] = [start_pt.copy()]
    for _op, args in cmds_mm[:-1]:
        starts.append(np.array([args[-2], args[-1]], dtype=np.float64))
    lens = [_cmd_arc_len_mm(starts[i], cmds_mm[i][0], cmds_mm[i][1]) for i in range(n)]

    # 1) Prefer midpoint of longest straight L segment >= 0.80 mm (both halves >= 0.40 mm, exact 180.0 deg seam!)
    best_l_idx = -1
    best_l_len = 0.0
    for i in range(n):
        if cmds_mm[i][0] == "L" and lens[i] >= 0.80 and lens[i] > best_l_len:
            best_l_len = lens[i]
            best_l_idx = i
    if best_l_idx >= 0:
        p0 = starts[best_l_idx]
        p1 = np.array([cmds_mm[best_l_idx][1][0], cmds_mm[best_l_idx][1][1]], dtype=np.float64)
        mid = 0.5 * (p0 + p1)
        first_cmd = (
            _straight_cubic_cmd_mm((float(mid[0]), float(mid[1])), (float(p1[0]), float(p1[1])))
            if not has_cubic
            else ("L", (float(p1[0]), float(p1[1])))
        )
        rotated = (
            [first_cmd]
            + cmds_mm[best_l_idx + 1 :]
            + cmds_mm[:best_l_idx]
            + [("L", (float(mid[0]), float(mid[1])))]
        )
        return mid, rotated

    def _seg_tans_mm(p_s: np.ndarray, op_c: str, args_c: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray]:
        if op_c == "L":
            p_e = np.array([args_c[0], args_c[1]], dtype=np.float64)
            u = _unit_vec_np(p_e - p_s)
            return u, -u
        p1_c = np.array([args_c[0], args_c[1]], dtype=np.float64)
        p2_c = np.array([args_c[2], args_c[3]], dtype=np.float64)
        p_e = np.array([args_c[4], args_c[5]], dtype=np.float64)
        t_s = _unit_vec_np(p1_c - p_s) if float(np.linalg.norm(p1_c - p_s)) > 1e-4 else _unit_vec_np(p_e - p_s)
        t_b = _unit_vec_np(p2_c - p_e) if float(np.linalg.norm(p2_c - p_e)) > 1e-4 else _unit_vec_np(p_s - p_e)
        return t_s, t_b

    junc_angles: List[Tuple[float, float, float, int]] = []
    for i in range(n):
        prev_i = (i - 1) % n
        _, tb_p = _seg_tans_mm(starts[prev_i], cmds_mm[prev_i][0], cmds_mm[prev_i][1])
        ts_c, _ = _seg_tans_mm(starts[i], cmds_mm[i][0], cmds_mm[i][1])
        ang_ana = math.degrees(math.acos(float(np.clip(np.dot(tb_p, ts_c), -1.0, 1.0))))
        p_back = _cmd_point_at_arc_dist_mm(starts[prev_i], cmds_mm[prev_i][0], cmds_mm[prev_i][1], 0.25, from_start=False)
        p_fwd = _cmd_point_at_arc_dist_mm(starts[i], cmds_mm[i][0], cmds_mm[i][1], 0.25, from_start=True)
        v_b = _unit_vec_np(p_back - starts[i])
        v_f = _unit_vec_np(p_fwd - starts[i])
        ang_ch = math.degrees(math.acos(float(np.clip(np.dot(v_b, v_f), -1.0, 1.0))))
        junc_angles.append((min(ang_ana, ang_ch), ang_ana, ang_ch, i))

    # 2) Pure smooth curved loop (e.g. circle/oval/pinhole): reuse existing >= 175 deg G1 junction (>= 160 deg chordal)
    best_j = max(junc_angles, key=lambda t: (t[0], t[1]))
    if best_j[1] >= 175.0 and best_j[2] >= 160.0:
        ji = best_j[3]
        return starts[ji].copy(), cmds_mm[ji:] + cmds_mm[:ji]

    # 3) Split longest straight/low-curvature cubic C segment >= 0.80 mm at t=0.5 (exact 180.0 deg C-inf seam!)
    best_c_idx = -1
    best_c_score = -1.0
    best_c_split = None
    for i in range(n):
        if cmds_mm[i][0] != "C" or lens[i] < 0.80:
            continue
        p0 = starts[i]
        x1, y1, x2, y2, x3, y3 = cmds_mm[i][1]
        p1 = np.array([x1, y1], dtype=np.float64)
        p2 = np.array([x2, y2], dtype=np.float64)
        p3 = np.array([x3, y3], dtype=np.float64)
        (q0, r0, s), (r1, q2) = _de_casteljau_half_mm(p0, p1, p2, p3)
        if float(np.linalg.norm(s - r0)) < 0.08 or float(np.linalg.norm(r1 - s)) < 0.08:
            continue
        l1 = _cubic_arc_len_mm(p0, q0, r0, s, steps=8)
        l2 = _cubic_arc_len_mm(s, r1, q2, p3, steps=8)
        if l1 < 0.38 or l2 < 0.38:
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
        rotated = (
            [("C", (float(r1[0]), float(r1[1]), float(q2[0]), float(q2[1]), float(p3[0]), float(p3[1])))]
            + cmds_mm[best_c_idx + 1 :]
            + cmds_mm[:best_c_idx]
            + [("C", (float(q0[0]), float(q0[1]), float(r0[0]), float(r0[1]), float(s[0]), float(s[1])))]
        )
        return s, rotated

    # 4) Compact-ring fallback: existing >= 150 deg junction, else split >= 0.52 mm segment, else max-angle vertex
    if best_j[0] >= 150.0:
        ji = best_j[3]
        return starts[ji].copy(), cmds_mm[ji:] + cmds_mm[:ji]
    best_fb_l = max(
        ((lens[i], i) for i in range(n) if cmds_mm[i][0] == "L" and lens[i] >= 0.52),
        default=(0.0, -1),
    )
    if best_fb_l[1] >= 0:
        i = best_fb_l[1]
        p1 = np.array([cmds_mm[i][1][0], cmds_mm[i][1][1]], dtype=np.float64)
        mid = 0.5 * (starts[i] + p1)
        first_cmd = (
            _straight_cubic_cmd_mm((float(mid[0]), float(mid[1])), (float(p1[0]), float(p1[1])))
            if (not has_cubic and best_fb_l[0] >= 0.60)
            else ("L", (float(p1[0]), float(p1[1])))
        )
        return mid, (
            [first_cmd]
            + cmds_mm[i + 1 :]
            + cmds_mm[:i]
            + [("L", (float(mid[0]), float(mid[1])))]
        )
    best_fb_c = max(
        ((lens[i], i) for i in range(n) if cmds_mm[i][0] == "C" and lens[i] >= 0.52),
        default=(0.0, -1),
    )
    if best_fb_c[1] >= 0:
        i = best_fb_c[1]
        p0 = starts[i]
        x1, y1, x2, y2, x3, y3 = cmds_mm[i][1]
        p1 = np.array([x1, y1], dtype=np.float64)
        p2 = np.array([x2, y2], dtype=np.float64)
        p3 = np.array([x3, y3], dtype=np.float64)
        (q0, r0, s), (r1, q2) = _de_casteljau_half_mm(p0, p1, p2, p3)
        if (
            float(np.linalg.norm(s - r0)) > 1e-3
            and float(np.linalg.norm(r1 - s)) > 1e-3
            and _cubic_arc_len_mm(p0, q0, r0, s, steps=8) >= 0.26
            and _cubic_arc_len_mm(s, r1, q2, p3, steps=8) >= 0.26
        ):
            return s, (
                [("C", (float(r1[0]), float(r1[1]), float(q2[0]), float(q2[1]), float(p3[0]), float(p3[1])))]
                + cmds_mm[i + 1 :]
                + cmds_mm[:i]
                + [("C", (float(q0[0]), float(q0[1]), float(r0[0]), float(r0[1]), float(s[0]), float(s[1])))]
            )
    ji = best_j[3]
    return starts[ji].copy(), cmds_mm[ji:] + cmds_mm[:ji]


def _serialize_poly_ring_mid_edge_pt(pts_mm: np.ndarray) -> Tuple[str, int, int]:
    """Serialize a closed mm polygon ring with M..Z placed at the midpoint of its longest edge (180 deg flat seam)."""
    n = len(pts_mm)
    if n < 3:
        return "", 0, 0
    edge_lens = np.linalg.norm(np.roll(pts_mm, -1, axis=0) - pts_mm, axis=1)
    best_e = int(np.argmax(edge_lens))
    best_len = float(edge_lens[best_e])
    if best_len >= 0.52:
        mid = 0.5 * (pts_mm[best_e] + pts_mm[(best_e + 1) % n])
        sx_pt = round(float(mid[0]) * PT_PER_MM, 2)
        sy_pt = round(float(mid[1]) * PT_PER_MM, 2)
        parts: List[str] = [f"M {sx_pt:.2f} {sy_pt:.2f}"]
        n_c = 0
        n_l = 0
        p_first = pts_mm[(best_e + 1) % n]
        fx_pt = round(float(p_first[0]) * PT_PER_MM, 2)
        fy_pt = round(float(p_first[1]) * PT_PER_MM, 2)
        if best_len >= 0.60:
            c1x = round(sx_pt + (fx_pt - sx_pt) / 3.0, 2)
            c1y = round(sy_pt + (fy_pt - sy_pt) / 3.0, 2)
            c2x = round(sx_pt + 2.0 * (fx_pt - sx_pt) / 3.0, 2)
            c2y = round(sy_pt + 2.0 * (fy_pt - sy_pt) / 3.0, 2)
            parts.append(f"C {c1x:.2f} {c1y:.2f} {c2x:.2f} {c2y:.2f} {fx_pt:.2f} {fy_pt:.2f}")
            n_c += 1
        else:
            parts.append(f"L {fx_pt:.2f} {fy_pt:.2f}")
            n_l += 1
        for step in range(2, n + 1):
            p = pts_mm[(best_e + step) % n]
            px = round(float(p[0]) * PT_PER_MM, 2)
            py = round(float(p[1]) * PT_PER_MM, 2)
            parts.append(f"L {px:.2f} {py:.2f}")
            n_l += 1
        parts.append(f"L {sx_pt:.2f} {sy_pt:.2f}")
        n_l += 1
        parts.append("Z")
        return " ".join(parts), n_c, n_l

    # Fallback: rotate to vertex with largest interior angle
    best_v = 0
    best_ang = -1.0
    for i in range(n):
        v1 = _unit_vec_np(pts_mm[(i - 1) % n] - pts_mm[i])
        v2 = _unit_vec_np(pts_mm[(i + 1) % n] - pts_mm[i])
        ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2), -1.0, 1.0))))
        if ang > best_ang:
            best_ang = ang
            best_v = i
    pts_rot = np.roll(pts_mm, -best_v, axis=0)
    sx_pt = round(float(pts_rot[0, 0]) * PT_PER_MM, 2)
    sy_pt = round(float(pts_rot[0, 1]) * PT_PER_MM, 2)
    parts = [f"M {sx_pt:.2f} {sy_pt:.2f}"]
    n_l = 0
    for p in pts_rot[1:]:
        parts.append(f"L {round(float(p[0]) * PT_PER_MM, 2):.2f} {round(float(p[1]) * PT_PER_MM, 2):.2f}")
        n_l += 1
    parts.append(f"L {sx_pt:.2f} {sy_pt:.2f}")
    n_l += 1
    parts.append("Z")
    return " ".join(parts), 0, n_l


def _is_exempt_registration_pinhole_mm(hole_poly_mm: Polygon, outer_bounds_mm: Tuple[float, float, float, float]) -> bool:
    """Return True if a mm-space interior hole matches an intentional circular registration pinhole near a frame corner."""
    area = float(hole_poly_mm.area)
    if not (_PINHOLE_MIN_AREA_MM2 <= area <= _PINHOLE_MAX_AREA_MM2):
        return False
    perim = float(hole_poly_mm.length)
    if perim <= 1e-6:
        return False
    circ = (4.0 * math.pi * area) / (perim * perim)
    if circ < _PINHOLE_MIN_CIRC:
        return False
    hx0, hy0, hx1, hy1 = hole_poly_mm.bounds
    bw = hx1 - hx0
    bh = hy1 - hy0
    if min(bw, bh) < _PINHOLE_MIN_DIAM_MM or max(bw, bh) > _PINHOLE_MAX_DIAM_MM:
        return False
    cx, cy = float(hole_poly_mm.centroid.x), float(hole_poly_mm.centroid.y)
    minx, miny, maxx, maxy = outer_bounds_mm
    d_corner = min(
        math.hypot(cx - kx, cy - ky)
        for kx, ky in ((minx, miny), (maxx, miny), (minx, maxy), (maxx, maxy))
    )
    if d_corner > _PINHOLE_MAX_CORNER_DIST_MM:
        return False
    return not hole_poly_mm.buffer(-0.5 * _CONFETTI_MIN_INSCRIBED_MM).is_empty


def _classify_interior_hole_mm(
    hole_poly_mm: Polygon, outer_bounds_mm: Tuple[float, float, float, float]
) -> Tuple[bool, bool, bool]:
    """Return (keep, is_pinhole, is_borderline) for a mm-space interior hole polygon."""
    if hole_poly_mm.is_empty:
        return False, False, False
    if _is_exempt_registration_pinhole_mm(hole_poly_mm, outer_bounds_mm):
        return True, True, False
    area = float(hole_poly_mm.area)
    if area < _CONFETTI_MIN_HOLE_AREA_MM2:
        return False, False, False
    if hole_poly_mm.buffer(-0.5 * _CONFETTI_MIN_INSCRIBED_MM).is_empty:
        return False, False, False
    is_borderline = (area < 3.80) or hole_poly_mm.buffer(-0.50).is_empty
    return True, False, is_borderline


def _fitted_hole_d_pt_passes_confetti_gate(d_pt: str) -> bool:
    """Verify a borderline post-fit non-pinhole interior ring still satisfies area >= 3.0 mm^2 and width >= 0.80 mm."""
    if not d_pt or not d_pt.strip():
        return False
    subs = _sample_subpaths_mm(d_pt, mat=IDENTITY_MAT)
    if not subs:
        return False
    pts, closed = subs[0]
    if not closed or len(pts) < 3:
        return False
    try:
        hp = Polygon(pts)
        if not hp.is_valid:
            hp = hp.buffer(0)
        if hp.is_empty:
            return False
        if float(hp.area) < _CONFETTI_MIN_HOLE_AREA_MM2:
            return False
        return not hp.buffer(-0.5 * _CONFETTI_MIN_INSCRIBED_MM).is_empty
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Core SVG / Shapely / resvg_py Millimeter Helpers
# ---------------------------------------------------------------------------

def rasterize_svg_d_to_mask(
    d_str_pt: str,
    w_mm: float,
    h_mm: float,
    ppm: float = 5.0,
) -> np.ndarray:
    """Rasterize an SVG path d (in pt) onto an aligned boolean mask (H, W) via resvg_py (<5 ms)."""
    w_px = max(1, int(round(float(w_mm) * float(ppm))))
    h_px = max(1, int(round(float(h_mm) * float(ppm))))
    if not d_str_pt or not d_str_pt.strip():
        return np.zeros((h_px, w_px), dtype=bool)
    w_pt = float(w_mm) * PT_PER_MM
    h_pt = float(h_mm) * PT_PER_MM
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w_px}" height="{h_px}" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}">'
        f'<rect x="0" y="0" width="{w_pt:.4f}" height="{h_pt:.4f}" fill="#000000"/>'
        f'<path d="{d_str_pt}" fill="#FFFFFF" fill-rule="nonzero"/>'
        f"</svg>"
    )
    png_bytes = resvg_py.svg_to_bytes(svg_string=svg, width=w_px, height=h_px)
    with Image.open(io.BytesIO(png_bytes)) as im:
        arr = np.asarray(im.convert("L"), dtype=np.uint8)
    if arr.shape != (h_px, w_px):
        arr = cv2.resize(arr, (w_px, h_px), interpolation=cv2.INTER_AREA)
    return arr >= 128


def _unit_vec_np(v: np.ndarray) -> np.ndarray:
    """Return unit 2D vector or [1, 0] if degenerate."""
    n = float(np.linalg.norm(v))
    return (v / n) if n > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)


def _eval_cubic_np(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Evaluate 2D cubic Bezier at parameter array u in [0, 1]."""
    u1 = u[:, None]
    mt = 1.0 - u1
    return (mt ** 3) * p0 + 3.0 * (mt ** 2) * u1 * p1 + 3.0 * mt * (u1 ** 2) * p2 + (u1 ** 3) * p3


def _cubic_arc_len_mm(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray, steps: int = 12) -> float:
    """Approximate arc length of a 2D cubic Bezier in mm."""
    u = np.linspace(0.0, 1.0, steps + 1)
    pts = _eval_cubic_np(p0, p1, p2, p3, u)
    return float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=1)))


def _is_safe_drag_blade_cubic(
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    *,
    min_len_mm: float = 0.36,
    min_interior_deg: float = 34.0,
) -> bool:
    """Return True if a cubic Bezier segment is >= min_len_mm and free of internal cusps or tight U-turns."""
    arc_len = _cubic_arc_len_mm(p0, p1, p2, p3, steps=12)
    if arc_len < float(min_len_mm):
        return False
    v0 = p1 - p0
    v1 = p2 - p1
    v2 = p3 - p2
    l0, l1, l2 = float(np.linalg.norm(v0)), float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
    # O(1) hodograph cone fast-accept (identical criterion to drag-blade hardener)
    if l0 > 1e-4 and l1 > 1e-4 and l2 > 1e-4:
        u0, u1, u2 = v0 / l0, v1 / l1, v2 / l2
        if float(np.dot(u0, u1)) >= 0.72 and float(np.dot(u1, u2)) >= 0.72 and float(np.dot(u0, u2)) >= 0.30:
            return True
    # Sample derivative & cumulative turn to guarantee zero internal cusps or <=0.58mm U-turns
    ts = np.linspace(0.0, 1.0, 29)
    mt = 1.0 - ts
    px = (mt ** 3) * p0[0] + 3.0 * (mt ** 2) * ts * p1[0] + 3.0 * mt * (ts ** 2) * p2[0] + (ts ** 3) * p3[0]
    py = (mt ** 3) * p0[1] + 3.0 * (mt ** 2) * ts * p1[1] + 3.0 * mt * (ts ** 2) * p2[1] + (ts ** 3) * p3[1]
    vx = 3.0 * (mt ** 2) * (p1[0] - p0[0]) + 6.0 * mt * ts * (p2[0] - p1[0]) + 3.0 * (ts ** 2) * (p3[0] - p2[0])
    vy = 3.0 * (mt ** 2) * (p1[1] - p0[1]) + 6.0 * mt * ts * (p2[1] - p1[1]) + 3.0 * (ts ** 2) * (p3[1] - p2[1])
    spds = np.hypot(vx, vy)
    if float(np.min(spds)) <= 1e-5:
        return False
    tx = vx / spds
    ty = vy / spds
    seg_ds = np.hypot(np.diff(px), np.diff(py))
    cum_s = np.concatenate([[0.0], np.cumsum(seg_ds)])
    dots = np.clip(tx[:-1] * tx[1:] + ty[:-1] * ty[1:], -1.0, 1.0)
    cross = tx[:-1] * ty[1:] - ty[:-1] * tx[1:]
    step_turns = np.abs(np.degrees(np.arctan2(cross, dots)))
    if float(np.max(step_turns)) > (180.0 - float(min_interior_deg)):
        return False
    cum_turn = np.concatenate([[0.0], np.cumsum(step_turns)])
    left = 0
    for right in range(1, len(ts)):
        while left < right and (cum_s[right] - cum_s[left]) > 0.58:
            left += 1
        if left < right:
            d_lr = float(np.clip(tx[left] * tx[right] + ty[left] * ty[right], -1.0, 1.0))
            net_turn = math.degrees(math.acos(d_lr))
            if net_turn >= 128.0 and (cum_turn[right] - cum_turn[left]) >= 128.0:
                return False
    return True


def _detect_sharp_corners_mm(
    pts_mm: np.ndarray,
    corner_turn_deg: float = 55.0,
    window_mm: float = 1.05,
) -> List[int]:
    """Detect true geometric/architectural corners (interior angle < 125 deg, i.e. turn >= 55 deg) without raster noise."""
    n = len(pts_mm)
    if n < 3:
        return []
    seg_lens = np.linalg.norm(np.roll(pts_mm, -1, axis=0) - pts_mm, axis=1)
    perim = float(seg_lens.sum())
    if perim <= 1e-6:
        return []
    win = max(perim * 0.16, 0.35) if perim < float(window_mm) * 2.6 else float(window_mm)

    s_single = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_3 = np.concatenate([s_single[:-1], s_single[:-1] + perim, s_single + 2.0 * perim])
    pts_3 = np.vstack([pts_mm, pts_mm, pts_mm, pts_mm[:1]])
    s_mid = s_single[:-1] + perim

    def _sample_at(s_q: np.ndarray) -> np.ndarray:
        idx = np.clip(np.searchsorted(s_3, s_q, side="right") - 1, 0, len(pts_3) - 2)
        ds = np.maximum(s_3[idx + 1] - s_3[idx], 1e-12)
        alpha = np.clip((s_q - s_3[idx]) / ds, 0.0, 1.0)
        return pts_3[idx] + alpha[:, None] * (pts_3[idx + 1] - pts_3[idx])

    p_prev = _sample_at(s_mid - win)
    p_next = _sample_at(s_mid + win)
    v_in = pts_mm - p_prev
    v_out = p_next - pts_mm
    n_in = np.maximum(np.linalg.norm(v_in, axis=1, keepdims=True), 1e-12)
    n_out = np.maximum(np.linalg.norm(v_out, axis=1, keepdims=True), 1e-12)
    turn_macro = np.degrees(np.arccos(np.clip(np.sum((v_in / n_in) * (v_out / n_out), axis=1), -1.0, 1.0)))

    e_prev = pts_mm - np.roll(pts_mm, 1, axis=0)
    e_next = np.roll(pts_mm, -1, axis=0) - pts_mm
    l_prev = np.linalg.norm(e_prev, axis=1)
    l_next = np.linalg.norm(e_next, axis=1)
    long_both = (l_prev >= max(0.75 * win, 0.80)) & (l_next >= max(0.75 * win, 0.80))
    cos_loc = np.clip(
        np.sum((e_prev / np.maximum(l_prev[:, None], 1e-12)) * (e_next / np.maximum(l_next[:, None], 1e-12)), axis=1),
        -1.0,
        1.0,
    )
    turn_loc = np.degrees(np.arccos(cos_loc))
    eff_turn = np.where(long_both, np.maximum(turn_macro, turn_loc), turn_macro)

    # Secondary compact-scale corner probe preserves crisp 2.5-4.0mm pine tips, crenellations, & leaf tips (<118 deg)
    # without firing on 0.20mm 5-ppm diagonal raster staircases (whose 0.65mm chord turn stays <20 deg).
    sub_win = min(win, 0.65)
    if perim >= 2.2 and sub_win < win - 0.10:
        sp_prev = _sample_at(s_mid - sub_win)
        sp_next = _sample_at(s_mid + sub_win)
        sv_in = pts_mm - sp_prev
        sv_out = sp_next - pts_mm
        sn_in = np.maximum(np.linalg.norm(sv_in, axis=1, keepdims=True), 1e-12)
        sn_out = np.maximum(np.linalg.norm(sv_out, axis=1, keepdims=True), 1e-12)
        turn_sub = np.degrees(np.arccos(np.clip(np.sum((sv_in / sn_in) * (sv_out / sn_out), axis=1), -1.0, 1.0)))
        eff_turn = np.where(turn_sub >= max(62.0, float(corner_turn_deg) + 5.0), np.maximum(eff_turn, turn_sub), eff_turn)

    cand = np.where(eff_turn >= float(corner_turn_deg))[0]
    if len(cand) == 0:
        return []
    order = cand[np.argsort(-eff_turn[cand])]
    chosen: List[int] = []
    chosen_s: List[float] = []
    nms_rad = max(0.45, min(win, 0.85) * 0.80)
    for idx in order:
        si = float(s_single[idx])
        if all(min(abs(si - sc), perim - abs(si - sc)) >= nms_rad for sc in chosen_s):
            chosen.append(int(idx))
            chosen_s.append(si)
    chosen.sort()
    return chosen


def _taubin_smooth_chain_mm(
    chain_mm: np.ndarray,
    *,
    max_disp_mm: float = 0.14,
    n_iters: int = 4,
    closed: bool = False,
) -> np.ndarray:
    """Apply shrinkage-free bounded Taubin smoothing on an organic chain while pinning sharp corner endpoints."""
    n = len(chain_mm)
    if n <= (4 if not closed else 5) or n_iters <= 0:
        return chain_mm.copy()
    orig = chain_mm.copy()
    cur = chain_mm.copy()
    for _ in range(n_iters):
        for lam in (0.45, -0.47):
            if closed:
                avg = 0.5 * (np.roll(cur, 1, axis=0) + np.roll(cur, -1, axis=0))
                nxt = cur + lam * (avg - cur)
            else:
                nxt = cur.copy()
                avg = 0.5 * (cur[:-2] + cur[2:])
                nxt[1:-1] = cur[1:-1] + lam * (avg - cur[1:-1])
            delta = nxt - orig
            dist = np.linalg.norm(delta, axis=1, keepdims=True)
            over = dist > float(max_disp_mm)
            nxt = np.where(over, orig + delta * (float(max_disp_mm) / np.maximum(dist, 1e-12)), nxt)
            cur = nxt
    return cur


def _resample_chain_mm(chain_mm: np.ndarray, step_mm: float = 0.50) -> np.ndarray:
    """Resample an open polyline chain uniformly at ~step_mm while preserving exact start and end points."""
    if len(chain_mm) <= 2:
        return chain_mm.copy()
    diffs = np.diff(chain_mm, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    total_len = float(seg_lens.sum())
    if total_len <= float(step_mm) * 1.5:
        return chain_mm.copy()
    n_steps = max(2, int(round(total_len / float(step_mm))))
    s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_q = np.linspace(0.0, total_len, n_steps + 1)
    idx = np.clip(np.searchsorted(s, s_q, side="right") - 1, 0, len(chain_mm) - 2)
    ds = np.maximum(s[idx + 1] - s[idx], 1e-12)
    alpha = np.clip((s_q - s[idx]) / ds, 0.0, 1.0)
    out = chain_mm[idx] + alpha[:, None] * (chain_mm[idx + 1] - chain_mm[idx])
    out[0] = chain_mm[0]
    out[-1] = chain_mm[-1]
    return out


def _chain_endpoint_tangent_mm(chain_mm: np.ndarray, *, from_start: bool, window_mm: float = 0.90) -> np.ndarray:
    """Estimate smooth unit inward tangent at start or end of a polyline chain over window_mm."""
    if len(chain_mm) <= 2:
        return _unit_vec_np(chain_mm[1] - chain_mm[0]) if from_start else _unit_vec_np(chain_mm[-2] - chain_mm[-1])
    if from_start:
        p0 = chain_mm[0]
        acc = 0.0
        idx = 1
        while idx < len(chain_mm) - 1:
            acc += float(np.linalg.norm(chain_mm[idx] - chain_mm[idx - 1]))
            if acc >= float(window_mm):
                break
            idx += 1
        return _unit_vec_np(chain_mm[idx] - p0)
    pN = chain_mm[-1]
    acc = 0.0
    idx = len(chain_mm) - 2
    while idx > 0:
        acc += float(np.linalg.norm(chain_mm[idx + 1] - chain_mm[idx]))
        if acc >= float(window_mm):
            break
        idx -= 1
    return _unit_vec_np(chain_mm[idx] - pN)


def _fit_schneider_cubic_mm(
    pts: np.ndarray,
    t_left: np.ndarray,
    t_right: np.ndarray,
    u: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit a single cubic Bezier to pts given endpoint unit tangents and parameter vector u."""
    p0, p3 = pts[0], pts[-1]
    u1 = u
    mt = 1.0 - u1
    b0 = mt ** 3
    b1 = 3.0 * u1 * (mt ** 2)
    b2 = 3.0 * (u1 ** 2) * mt
    b3 = u1 ** 3
    a1 = b1[:, None] * t_left[None, :]
    a2 = b2[:, None] * t_right[None, :]
    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))
    rhs = pts - ((b0 + b1)[:, None] * p0 + (b2 + b3)[:, None] * p3)
    x0 = float(np.sum(a1 * rhs))
    x1 = float(np.sum(a2 * rhs))
    det = c00 * c11 - c01 * c01
    if abs(det) > 1e-9:
        alpha_l = (c11 * x0 - c01 * x1) / det
        alpha_r = (c00 * x1 - c01 * x0) / det
    else:
        alpha_l = alpha_r = -1.0
    chord = float(np.linalg.norm(p3 - p0))
    lo = max(1e-4, 0.06 * chord)
    hi = max(lo + 1e-4, 0.72 * chord)
    if alpha_l < lo or alpha_r < lo or alpha_l > hi or alpha_r > hi:
        alpha_l = alpha_r = max(1e-4, chord / 3.0)
    return p0, p0 + t_left * alpha_l, p3 + t_right * alpha_r, p3


def _reparameterize_cubic_nr(
    pts: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    p3: np.ndarray,
    u: np.ndarray,
) -> np.ndarray:
    """Perform one Newton-Raphson parameter refinement step for Philip Schneider cubic fitting."""
    u1 = u[:, None]
    mt = 1.0 - u1
    q = (mt ** 3) * p0 + 3.0 * (mt ** 2) * u1 * p1 + 3.0 * mt * (u1 ** 2) * p2 + (u1 ** 3) * p3
    q1 = 3.0 * (mt ** 2) * (p1 - p0) + 6.0 * mt * u1 * (p2 - p1) + 3.0 * (u1 ** 2) * (p3 - p2)
    q2 = 6.0 * mt * (p2 - 2.0 * p1 + p0) + 6.0 * u1 * (p3 - 2.0 * p2 + p1)
    diff = q - pts
    num = np.sum(diff * q1, axis=1)
    den = np.sum(q1 * q1 + diff * q2, axis=1)
    step = np.where(np.abs(den) > 1e-10, num / np.where(np.abs(den) > 1e-10, den, 1.0), 0.0)
    u_new = np.clip(u - np.clip(step, -0.15, 0.15), 0.0, 1.0)
    u_new[0] = 0.0
    u_new[-1] = 1.0
    # Enforce monotonic parameterization
    u_new = np.maximum.accumulate(u_new)
    return u_new


def _polyline_max_dist_mm(queries: np.ndarray, poly: np.ndarray) -> float:
    """Compute max Euclidean distance from query points to polyline segments in mm."""
    a = poly[:-1]
    b = poly[1:]
    ab = b - a
    ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    ap = queries[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d2 = np.sum((queries[:, None, :] - proj) ** 2, axis=2)
    return float(np.sqrt(np.min(d2, axis=1).max()))


def _fit_curved_chain_recursive_mm(
    pts: np.ndarray,
    t_left: np.ndarray,
    t_right: np.ndarray,
    max_err_mm: float,
    *,
    straight_tol_mm: float = 0.065,
    min_seg_mm: float = 0.36,
    depth: int = 0,
    max_depth: int = 9,
) -> List[Tuple[str, Tuple[float, ...]]]:
    """Fit a corner-free chain to smooth Schneider/Catmull-Rom cubic Beziers, emitting L only for true straight lines."""
    pA, pB = pts[0], pts[-1]
    ab = pB - pA
    chord = float(np.linalg.norm(ab))
    seg_lens = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc_len = float(seg_lens.sum())
    if len(pts) <= 2:
        return [("L", (float(pB[0]), float(pB[1])))]

    # Straight-line fast path: only when points AND endpoint tangents align strictly along chord
    if chord > 1e-6:
        u_ab = ab / chord
        ap = pts - pA
        t_proj = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / (chord * chord), 0.0, 1.0)
        proj = pA + t_proj[:, None] * ab[None, :]
        chord_err = float(np.linalg.norm(pts - proj, axis=1).max())
        ang_l = math.degrees(math.acos(float(np.clip(np.dot(t_left, u_ab), -1.0, 1.0))))
        ang_r = math.degrees(math.acos(float(np.clip(np.dot(t_right, -u_ab), -1.0, 1.0))))
        if chord_err <= float(straight_tol_mm) and ang_l <= 9.0 and ang_r <= 9.0:
            return [("L", (float(pB[0]), float(pB[1])))]
    else:
        chord_err = float(np.linalg.norm(pts - pA, axis=1).max())

    # Philip Schneider least-squares cubic fit with 3 Newton-Raphson reparameterization steps
    u = np.concatenate([[0.0], np.cumsum(seg_lens)]) / max(arc_len, 1e-12)
    p0, p1, p2, p3 = _fit_schneider_cubic_mm(pts, t_left, t_right, u)
    pred = _eval_cubic_np(p0, p1, p2, p3, u)
    errs = np.linalg.norm(pts - pred, axis=1)
    split = int(np.argmax(errs))
    best_err = float(errs[split])
    best_ctrl = (p0, p1, p2, p3)
    best_split = split

    if best_err > float(max_err_mm) and best_err < float(max_err_mm) * 4.5:
        u_cur = u
        for _ in range(3):
            u_cur = _reparameterize_cubic_nr(pts, *best_ctrl, u_cur)
            c_try = _fit_schneider_cubic_mm(pts, t_left, t_right, u_cur)
            pr_try = _eval_cubic_np(*c_try, u_cur)
            er_try = np.linalg.norm(pts - pr_try, axis=1)
            sp_try = int(np.argmax(er_try))
            em_try = float(er_try[sp_try])
            if em_try < best_err:
                best_err = em_try
                best_ctrl = c_try
                best_split = sp_try
            if best_err <= float(max_err_mm):
                break

    p0, p1, p2, p3 = best_ctrl
    if best_err <= float(max_err_mm):
        u_dense = np.linspace(0.0, 1.0, 21)
        c_dense = _eval_cubic_np(p0, p1, p2, p3, u_dense)
        rev_err = _polyline_max_dist_mm(c_dense, pts)
        if rev_err <= float(max_err_mm) * 1.25 and _is_safe_drag_blade_cubic(p0, p1, p2, p3, min_len_mm=min_seg_mm):
            return [("C", (float(p1[0]), float(p1[1]), float(p2[0]), float(p2[1]), float(p3[0]), float(p3[1])))]
        best_split = len(pts) // 2

    # Split only when both sub-chains stay safely above drag-blade minimum segment length
    cum_s = np.concatenate([[0.0], np.cumsum(seg_lens)])
    min_sub_arc = max(float(min_seg_mm) * 1.15, 0.44)
    can_split = (depth < max_depth) and (len(pts) >= 4) and (arc_len >= 2.0 * min_sub_arc)
    if can_split:
        sp = max(1, min(len(pts) - 2, best_split))
        if cum_s[sp] < min_sub_arc or (arc_len - cum_s[sp]) < min_sub_arc:
            # Find index nearest to midpoint arc length
            sp = int(np.argmin(np.abs(cum_s - 0.5 * arc_len)))
            sp = max(1, min(len(pts) - 2, sp))
        if cum_s[sp] >= min_sub_arc and (arc_len - cum_s[sp]) >= min_sub_arc:
            # Smooth G1 interior tangent across split vertex
            k_lo = max(0, sp - 2)
            k_hi = min(len(pts) - 1, sp + 2)
            t_mid = _unit_vec_np(pts[k_lo] - pts[k_hi])
            return (
                _fit_curved_chain_recursive_mm(
                    pts[: sp + 1], t_left, t_mid, max_err_mm,
                    straight_tol_mm=straight_tol_mm, min_seg_mm=min_seg_mm, depth=depth + 1, max_depth=max_depth,
                )
                + _fit_curved_chain_recursive_mm(
                    pts[sp:], -t_mid, t_right, max_err_mm,
                    straight_tol_mm=straight_tol_mm, min_seg_mm=min_seg_mm, depth=depth + 1, max_depth=max_depth,
                )
            )

    # Leaf curved chain: emit smooth G1 Catmull-Rom / Hermite cubic if cusp-free, else damped cubic, else L
    if chord >= float(min_seg_mm) * 0.90 and chord_err > 0.03:
        for blend, scale_h in ((0.0, 1.0 / 3.0), (0.35, 0.28), (0.60, 0.25)):
            u_ab = ab / max(chord, 1e-12)
            tl = _unit_vec_np((1.0 - blend) * t_left + blend * u_ab)
            tr = _unit_vec_np((1.0 - blend) * t_right - blend * u_ab)
            hp1 = pA + tl * (chord * scale_h)
            hp2 = pB + tr * (chord * scale_h)
            if _is_safe_drag_blade_cubic(pA, hp1, hp2, pB, min_len_mm=min_seg_mm):
                return [("C", (float(hp1[0]), float(hp1[1]), float(hp2[0]), float(hp2[1]), float(pB[0]), float(pB[1])))]
    return [("L", (float(pB[0]), float(pB[1])))]


def _relieve_acute_corners_mm(pts_mm: np.ndarray, corners: List[int], min_interior_deg: float = 36.0, bevel_mm: float = 0.44) -> Tuple[np.ndarray, List[int]]:
    """Collapse sub-0.38mm micro-edges near sharp corners and bevel ultra-acute <36 deg hairpins before spline fitting."""
    n = len(pts_mm)
    if n < 3 or not corners:
        return pts_mm, corners
    # Drop any corner whose arc-length gap from the previous corner is < 0.44 mm
    seg_lens = np.linalg.norm(np.roll(pts_mm, -1, axis=0) - pts_mm, axis=1)
    perim = float(seg_lens.sum())
    s_cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    kept_c: List[int] = []
    for ci in corners:
        if not kept_c:
            kept_c.append(ci)
            continue
        gap = float(s_cum[ci] - s_cum[kept_c[-1]])
        if gap >= 0.44:
            kept_c.append(ci)
    if len(kept_c) >= 2 and (perim - float(s_cum[kept_c[-1]] - s_cum[kept_c[0]])) < 0.44:
        kept_c.pop()

    # Check if any sharp corner forms a < min_interior_deg razor hairpin across its macro legs
    corner_set = set(kept_c)
    out_pts: List[np.ndarray] = []
    out_corners: List[int] = []
    for idx in range(n):
        p_cur = pts_mm[idx]
        if idx not in corner_set:
            out_pts.append(p_cur)
            continue
        p_prev = pts_mm[(idx - 1) % n]
        p_next = pts_mm[(idx + 1) % n]
        v1 = p_prev - p_cur
        v2 = p_next - p_cur
        l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if l1 > 1e-6 and l2 > 1e-6:
            ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))))
            if ang < float(min_interior_deg):
                d1 = min(float(bevel_mm), 0.44 * l1)
                d2 = min(float(bevel_mm), 0.44 * l2)
                b1 = p_cur + (v1 / l1) * d1
                b2 = p_cur + (v2 / l2) * d2
                if float(np.linalg.norm(b2 - b1)) >= 0.38:
                    out_corners.append(len(out_pts))
                    out_pts.append(b1)
                    out_corners.append(len(out_pts))
                    out_pts.append(b2)
                    continue
        out_corners.append(len(out_pts))
        out_pts.append(p_cur)
    return np.asarray(out_pts, dtype=np.float64), out_corners


def _pca_line_mm(seg_pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fit a 2D line (mean point, unit direction) to segment samples via 2x2 PCA."""
    mu = seg_pts.mean(axis=0)
    c = seg_pts - mu
    _, eigvecs = np.linalg.eigh(c.T @ c)
    return mu, _unit_vec_np(eigvecs[:, 1])


def _intersect_lines_2d(p1: np.ndarray, d1: np.ndarray, p2: np.ndarray, d2: np.ndarray) -> Optional[np.ndarray]:
    """Return intersection of two 2D rays or None if nearly parallel."""
    cross = float(d1[0] * d2[1] - d1[1] * d2[0])
    if abs(cross) < 1e-6:
        return None
    dp = p2 - p1
    t = float(dp[0] * d2[1] - dp[1] * d2[0]) / cross
    return p1 + t * d1


def _refit_quad_corners_mm(pts_rot: np.ndarray, approx4: np.ndarray) -> Optional[np.ndarray]:
    """Reconstruct sharp architectural corners by intersecting straight lines fit to the 4 side cores."""
    idxs = [int(np.argmin(np.sum((pts_rot - v) ** 2, axis=1))) for v in approx4]
    idxs_sorted = sorted(set(idxs))
    if len(idxs_sorted) != 4:
        return None
    lines: List[Tuple[np.ndarray, np.ndarray]] = []
    for k in range(4):
        a = idxs_sorted[k]
        b = idxs_sorted[(k + 1) % 4]
        seg = pts_rot[a : b + 1] if b > a else np.vstack([pts_rot[a:], pts_rot[: b + 1]])
        if len(seg) >= 5:
            trim = max(1, int(round(0.18 * len(seg))))
            core = seg[trim:-trim] if (len(seg) - 2 * trim) >= 2 else seg
        else:
            core = seg
        lines.append(_pca_line_mm(core))
    corners: List[np.ndarray] = []
    for k in range(4):
        p_int = _intersect_lines_2d(*lines[(k - 1) % 4], *lines[k])
        if p_int is None:
            return None
        corners.append(p_int)
    return np.asarray(corners, dtype=np.float64)


def _detect_rectilinear_quad_ring_mm(pts_mm: np.ndarray, *, is_hole: bool = False) -> Optional[np.ndarray]:
    """Detect crisp 4-corner architectural openings (shoji panes, windows, doorways) to emit straight L edges without Taubin warping."""
    if len(pts_mm) < 4:
        return None
    try:
        poly = Polygon(pts_mm)
        if not poly.is_valid:
            poly = poly.buffer(0)
    except Exception:
        return None
    if not isinstance(poly, Polygon) or poly.is_empty:
        return None
    area = float(poly.area)
    if area < 3.0 or ((not is_hole) and area >= 250.0) or (is_hole and area >= 600.0):
        return None
    obb = poly.minimum_rotated_rectangle
    if not isinstance(obb, Polygon) or obb.area <= 1e-6:
        return None
    if (area / float(obb.area)) < 0.80:
        return None
    obb_c = np.asarray(obb.exterior.coords, dtype=np.float64)[:-1]
    if len(obb_c) != 4:
        return None
    min_dim = min(float(np.linalg.norm(obb_c[(i + 1) % 4] - obb_c[i])) for i in range(4))
    if min_dim < 0.85:
        return None

    # Require 4 genuine sharp corners (rejects large-radius rounded capsules/pills whose corner arcs lack sharp turns)
    corner_win = min(1.0, max(0.55, 0.32 * min_dim))
    sharp_c = _detect_sharp_corners_mm(pts_mm, corner_turn_deg=48.0, window_mm=corner_win)
    orig_sa = 0.5 * float(np.sum(pts_mm[:, 0] * np.roll(pts_mm[:, 1], -1) - np.roll(pts_mm[:, 0], -1) * pts_mm[:, 1]))

    def _validate_and_orient(q_pts: Optional[np.ndarray], *, dp_verified: bool = False) -> Optional[np.ndarray]:
        if q_pts is None or len(q_pts) != 4:
            return None
        for i in range(4):
            v1 = q_pts[(i - 1) % 4] - q_pts[i]
            v2 = q_pts[(i + 1) % 4] - q_pts[i]
            l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
            if l1 < 0.80 or l2 < 0.80:
                return None
            ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))))
            if not (75.0 <= ang <= 105.0):
                return None
        try:
            qp = Polygon(q_pts)
        except Exception:
            return None
        if not qp.is_valid or qp.is_empty:
            return None
        sym_frac = float(poly.symmetric_difference(qp).area) / max(area, 1e-6)
        if sym_frac > 0.14:
            return None
        max_c_dist = max(float(poly.distance(Point(float(v[0]), float(v[1])))) for v in q_pts)
        c_lim = min(0.80, max(0.50, 0.15 * min_dim))
        if max_c_dist > c_lim:
            return None
        if (not dp_verified) and len(sharp_c) < 3 and max_c_dist > min(0.58, 0.12 * min_dim):
            return None
        step = max(1, len(pts_mm) // 48)
        max_r_dev = max(float(qp.exterior.distance(Point(float(p[0]), float(p[1])))) for p in pts_mm[::step])
        if max_r_dev > min(0.62, max(0.42, 0.14 * min_dim)):
            return None
        q_out = np.asarray(q_pts, dtype=np.float64)
        q_sa = 0.5 * float(np.sum(q_out[:, 0] * np.roll(q_out[:, 1], -1) - np.roll(q_out[:, 0], -1) * q_out[:, 1]))
        if orig_sa * q_sa < 0.0:
            q_out = q_out[::-1].copy()
        return q_out

    # Centroid-rolled Douglas-Peucker simplification (eliminates closed-ring seam artifacts on straight window edges)
    cen = np.array([poly.centroid.x, poly.centroid.y], dtype=np.float64)
    k0 = int(np.argmax(np.sum((pts_mm - cen) ** 2, axis=1)))
    pts_rot = np.roll(pts_mm, -k0, axis=0)
    perim = float(poly.length)
    pts_cv = pts_rot.astype(np.float32).reshape(-1, 1, 2)
    dp_quad: Optional[np.ndarray] = None
    for frac in (0.025, 0.04, 0.055):
        eps = min(0.75, 0.16 * min_dim, max(0.18, frac * perim))
        approx = cv2.approxPolyDP(pts_cv, epsilon=float(eps), closed=True).reshape(-1, 2).astype(np.float64)
        if 4 < len(approx) <= 6:
            kept_v: List[np.ndarray] = []
            m_a = len(approx)
            for i in range(m_a):
                v1 = approx[(i - 1) % m_a] - approx[i]
                v2 = approx[(i + 1) % m_a] - approx[i]
                l1, l2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
                if l1 > 1e-6 and l2 > 1e-6:
                    ang = math.degrees(math.acos(float(np.clip(np.dot(v1, v2) / (l1 * l2), -1.0, 1.0))))
                    if ang < 162.0:
                        kept_v.append(approx[i])
            if len(kept_v) == 4:
                approx = np.asarray(kept_v, dtype=np.float64)
        if len(approx) == 4:
            dp_quad = approx
            break

    # Fast exact OBB path for orthogonal/rotated rectangular panes with slight SDF corner rounding
    if len(sharp_c) >= 3 or dp_quad is not None:
        q_obb = _validate_and_orient(obb_c, dp_verified=(dp_quad is not None))
        if q_obb is not None:
            return q_obb

    # Perspective / slightly tapered 4-corner quadrilateral openings via least-squares side-line intersection
    if dp_quad is not None:
        q_refit = _validate_and_orient(_refit_quad_corners_mm(pts_rot, dp_quad), dp_verified=True)
        if q_refit is not None:
            return q_refit
        q_dp = _validate_and_orient(dp_quad, dp_verified=True)
        if q_dp is not None:
            return q_dp
    return None


def _ring_d_is_drag_blade_clean(
    d_str: str,
    *,
    acute_deg: float = 34.0,
    micro_mm: float = 0.33,
) -> bool:
    """Return True when a single serialized SVG ring d-string has 0 hairpins, 0 micro-jitter, and 0 open cuts."""
    if not d_str or not d_str.strip():
        return False
    prim_subs = _parse_svg_subpath_primitives_mm(d_str, mat=IDENTITY_MAT, acute_deg=float(acute_deg))
    if not prim_subs:
        return False
    for prims, p_closed in prim_subs:
        hp, ms, _na, oc = _measure_primitive_subpath_hazards(
            prims, p_closed, acute_deg=float(acute_deg), micro_mm=float(micro_mm)
        )
        if hp or ms > 0 or oc > 0:
            return False
    return True


def _serialize_hardened_poly_ring_pt(pts_mm: np.ndarray) -> Tuple[str, int, int]:
    """Serialize a drag-blade-hardened closed mm ring as a clean mid-edge-seam closed M/L/Z path in pt."""
    return _serialize_poly_ring_mid_edge_pt(pts_mm)


def _fit_ring_mm_to_cubic_d_pt(
    coords_mm: Sequence[Tuple[float, float]],
    *,
    max_err_mm: float = 0.16,
    corner_turn_deg: float = 55.0,
    window_mm: float = 1.05,
    min_seg_mm: float = 0.36,
    is_hole: bool = False,
    is_pinhole: bool = False,
    _verify_drag_blade: bool = True,
    clamp_bounds_mm: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[str, int, int]:
    """Fit a single closed millimeter polygon ring into drag-blade-clean SVG M/L/C/Z commands in pt."""
    pts = np.asarray(coords_mm, dtype=np.float64)
    if len(pts) >= 2 and float(np.linalg.norm(pts[0] - pts[-1])) < 1e-6:
        pts = pts[:-1]
    if len(pts) < 3:
        return "", 0, 0
    # Deduplicate near-coincident vertices
    keep = [0]
    for i in range(1, len(pts)):
        if float(np.linalg.norm(pts[i] - pts[keep[-1]])) > 0.015:
            keep.append(i)
    pts = pts[keep]
    if len(pts) >= 2 and float(np.linalg.norm(pts[0] - pts[-1])) <= 0.015:
        pts = pts[:-1]
    if len(pts) < 3:
        return "", 0, 0
    raw_pts_mm = pts.copy()

    # Preserve crisp 4-corner rectilinear architectural openings (shoji windows, doorways) as straight L edges (never square off circular registration pinholes!)
    rect_quad = None if is_pinhole else _detect_rectilinear_quad_ring_mm(pts, is_hole=is_hole)
    if rect_quad is not None:
        return _serialize_poly_ring_mid_edge_pt(rect_quad)

    corners = _detect_sharp_corners_mm(pts, corner_turn_deg=corner_turn_deg, window_mm=window_mm)
    pts, corners = _relieve_acute_corners_mm(pts, corners, min_interior_deg=34.0, bevel_mm=0.38)
    n = len(pts)
    if n < 3:
        return "", 0, 0

    cmds_mm: List[Tuple[str, Tuple[float, ...]]] = []
    start_pt: np.ndarray

    if not corners:
        # Pure smooth organic closed loop (e.g. sun, cloud, balloon, circle, oval, eyelet hole):
        # Taubin-smooth cyclically and split into smooth G1 arcs so every segment becomes a clean cubic Bezier!
        sm = _taubin_smooth_chain_mm(pts, max_disp_mm=0.14, n_iters=4, closed=True)
        seg_lens = np.linalg.norm(np.roll(sm, -1, axis=0) - sm, axis=1)
        perim = float(seg_lens.sum())
        if perim < float(min_seg_mm) * 2.2:
            return "", 0, 0
        s_cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
        n_arcs = max(2, min(8, int(round(perim / 12.0))))
        if perim < 18.0:
            n_arcs = max(2, min(4, int(perim // max(float(min_seg_mm) * 1.4, 0.55))))
        split_idxs = sorted({int(np.argmin(np.abs(s_cum[:-1] - (perim * k / n_arcs)))) for k in range(n_arcs)})
        if len(split_idxs) < 2:
            split_idxs = [0, max(1, n // 2)]
        start_pt = sm[split_idxs[0]].copy()
        for si in range(len(split_idxs)):
            a = split_idxs[si]
            b = split_idxs[(si + 1) % len(split_idxs)]
            if b > a:
                raw_chain = sm[a : b + 1]
            else:
                raw_chain = np.vstack([sm[a:], sm[: b + 1]])
            chain = _resample_chain_mm(raw_chain, step_mm=0.48)
            # Cyclic G1 tangents from neighboring smoothed ring vertices
            t_l = _unit_vec_np(sm[(a + 1) % n] - sm[(a - 1) % n])
            t_r = _unit_vec_np(sm[(b - 1) % n] - sm[(b + 1) % n])
            cmds_mm.extend(
                _fit_curved_chain_recursive_mm(
                    chain, t_l, t_r, max_err_mm=max_err_mm,
                    straight_tol_mm=0.055, min_seg_mm=min_seg_mm,
                )
            )
    else:
        start_pt = pts[corners[0]].copy()
        for ci in range(len(corners)):
            a = corners[ci]
            b = corners[(ci + 1) % len(corners)]
            if b > a:
                raw_chain = pts[a : b + 1]
            elif b < a:
                raw_chain = np.vstack([pts[a:], pts[: b + 1]])
            else:
                raw_chain = np.vstack([pts[a:], pts[: a + 1]])

            p_a, p_b = raw_chain[0], raw_chain[-1]
            ab = p_b - p_a
            chord = float(np.linalg.norm(ab))
            if len(raw_chain) <= 2:
                cmds_mm.append(("L", (float(p_b[0]), float(p_b[1]))))
                continue

            # Check if corner-to-corner span is genuinely straight (frame rim, roof edge, window wall, banner edge)
            if chord > 1e-6:
                ap = raw_chain - p_a
                t_p = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / (chord * chord), 0.0, 1.0)
                proj = p_a + t_p[:, None] * ab[None, :]
                max_dev = float(np.linalg.norm(raw_chain - proj, axis=1).max())
                straight_dev_tol = min(0.13, max(0.075, 0.025 * chord))
                if max_dev <= straight_dev_tol:
                    cmds_mm.append(("L", (float(p_b[0]), float(p_b[1]))))
                    continue

            sm_chain = _taubin_smooth_chain_mm(raw_chain, max_disp_mm=0.14, n_iters=4, closed=False)
            chain = _resample_chain_mm(sm_chain, step_mm=0.48)
            t_l = _chain_endpoint_tangent_mm(chain, from_start=True, window_mm=min(0.95, 0.45 * chord))
            t_r = _chain_endpoint_tangent_mm(chain, from_start=False, window_mm=min(0.95, 0.45 * chord))
            cmds_mm.extend(
                _fit_curved_chain_recursive_mm(
                    chain, t_l, t_r, max_err_mm=max_err_mm,
                    straight_tol_mm=0.065, min_seg_mm=min_seg_mm,
                )
            )

    if not cmds_mm:
        return "", 0, 0

    # Filter/absorb any residual micro-segment (< 0.34 mm) before serializing so drag-blade hardener preserves verbatim
    cleaned_cmds: List[Tuple[str, Tuple[float, ...]]] = []
    cur = start_pt.copy()
    for op, args in cmds_mm:
        if op == "L":
            end_p = np.array([args[0], args[1]], dtype=np.float64)
            seg_l = float(np.linalg.norm(end_p - cur))
            if seg_l < 0.34 and cleaned_cmds:
                prev_op, prev_args = cleaned_cmds[-1]
                if prev_op == "L":
                    cleaned_cmds[-1] = ("L", (float(end_p[0]), float(end_p[1])))
                else:
                    x1, y1, x2, y2, _x3, _y3 = prev_args
                    cleaned_cmds[-1] = ("C", (x1, y1, x2, y2, float(end_p[0]), float(end_p[1])))
                cur = end_p
                continue
            if seg_l > 1e-5:
                cleaned_cmds.append((op, args))
                cur = end_p
        else:
            x1, y1, x2, y2, x3, y3 = args
            end_p = np.array([x3, y3], dtype=np.float64)
            arc_l = _cubic_arc_len_mm(cur, np.array([x1, y1]), np.array([x2, y2]), end_p, steps=8)
            if arc_l < 0.34 and cleaned_cmds:
                prev_op, prev_args = cleaned_cmds[-1]
                if prev_op == "L":
                    cleaned_cmds[-1] = ("L", (float(x3), float(y3)))
                else:
                    px1, py1, px2, py2, _px3, _py3 = prev_args
                    cleaned_cmds[-1] = ("C", (px1, py1, px2, py2, float(x3), float(y3)))
                cur = end_p
                continue
            if arc_l > 1e-5:
                cleaned_cmds.append((op, args))
                cur = end_p

    if not cleaned_cmds:
        return "", 0, 0

    # Guard against acute (< 34 deg) tangent junctions between consecutive commands so drag-blade hardener preserves 100% verbatim
    def _seg_start_end_tans(p_s: np.ndarray, op_c: str, args_c: Tuple[float, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if op_c == "L":
            p_e = np.array([args_c[0], args_c[1]], dtype=np.float64)
            u_f = _unit_vec_np(p_e - p_s)
            return p_e, u_f, -u_f
        p1_c = np.array([args_c[0], args_c[1]], dtype=np.float64)
        p2_c = np.array([args_c[2], args_c[3]], dtype=np.float64)
        p_e = np.array([args_c[4], args_c[5]], dtype=np.float64)
        t_s = _unit_vec_np(p1_c - p_s) if float(np.linalg.norm(p1_c - p_s)) > 1e-4 else _unit_vec_np(p_e - p_s)
        t_b = _unit_vec_np(p2_c - p_e) if float(np.linalg.norm(p2_c - p_e)) > 1e-4 else _unit_vec_np(p_s - p_e)
        return p_e, t_s, t_b

    for _j_pass in range(4):
        n_cl = len(cleaned_cmds)
        if n_cl < 2:
            break
        starts: List[np.ndarray] = [start_pt.copy()]
        for op_c, args_c in cleaned_cmds[:-1]:
            starts.append(np.array([args_c[-2], args_c[-1]], dtype=np.float64))
        fixed_any = False
        for idx_c in range(n_cl):
            prev_i = (idx_c - 1) % n_cl
            p_prev_s = starts[prev_i]
            p_cur_s = starts[idx_c]
            op_p, args_p = cleaned_cmds[prev_i]
            op_c, args_c = cleaned_cmds[idx_c]
            _pe_p, _ts_p, tb_p = _seg_start_end_tans(p_prev_s, op_p, args_p)
            pe_c, ts_c, _tb_c = _seg_start_end_tans(p_cur_s, op_c, args_c)
            ang_j = math.degrees(math.acos(float(np.clip(np.dot(tb_p, ts_c), -1.0, 1.0))))
            if ang_j >= 34.0:
                continue
            # Relax cubic handles toward chord if a fitted tangent caused an acute cusp at a corner
            relaxed = False
            if op_p == "C":
                x1, y1, x2, y2, x3, y3 = args_p
                p0_v, p3_v = p_prev_s, np.array([x3, y3], dtype=np.float64)
                np2 = 0.35 * np.array([x2, y2]) + 0.65 * (p3_v + (p0_v - p3_v) / 3.0)
                cleaned_cmds[prev_i] = ("C", (x1, y1, float(np2[0]), float(np2[1]), x3, y3))
                relaxed = True
            if op_c == "C":
                x1, y1, x2, y2, x3, y3 = args_c
                p0_v, p3_v = p_cur_s, np.array([x3, y3], dtype=np.float64)
                np1 = 0.35 * np.array([x1, y1]) + 0.65 * (p0_v + (p3_v - p0_v) / 3.0)
                cleaned_cmds[idx_c] = ("C", (float(np1[0]), float(np1[1]), x2, y2, x3, y3))
                relaxed = True
            if relaxed:
                fixed_any = True
                continue
            # Line-Line razor hairpin (< 34 deg): bevel tip with chord >= 0.38 mm when both legs allow it
            l_prev_leg = float(np.linalg.norm(p_cur_s - p_prev_s))
            l_cur_leg = float(np.linalg.norm(pe_c - p_cur_s))
            if l_prev_leg >= 0.90 and l_cur_leg >= 0.90:
                b_d = min(0.45, 0.38 * l_prev_leg, 0.38 * l_cur_leg)
                b1 = p_cur_s + tb_p * b_d
                b2 = p_cur_s + ts_c * b_d
                if float(np.linalg.norm(b2 - b1)) >= 0.38:
                    cleaned_cmds[prev_i] = ("L", (float(b1[0]), float(b1[1])))
                    cleaned_cmds.insert(idx_c, ("L", (float(b2[0]), float(b2[1]))))
                    if idx_c == 0:
                        start_pt = b1.copy()
                    fixed_any = True
                    break
        if not fixed_any:
            break

    # Clamp outer-shell vertices & Bezier control points inside poly.bounds (convex-hull property guarantees 0 overshoot!)
    if clamp_bounds_mm is not None:
        bx0, by0, bx1, by1 = clamp_bounds_mm
        start_pt = np.array(
            [min(max(float(start_pt[0]), bx0), bx1), min(max(float(start_pt[1]), by0), by1)],
            dtype=np.float64,
        )
        clamped_cmds: List[Tuple[str, Tuple[float, ...]]] = []
        for op_c, args_c in cleaned_cmds:
            if op_c == "L":
                clamped_cmds.append((
                    "L",
                    (min(max(float(args_c[0]), bx0), bx1), min(max(float(args_c[1]), by0), by1)),
                ))
            else:
                x1, y1, x2, y2, x3, y3 = args_c
                clamped_cmds.append((
                    "C",
                    (
                        min(max(float(x1), bx0), bx1), min(max(float(y1), by0), by1),
                        min(max(float(x2), bx0), bx1), min(max(float(y2), by0), by1),
                        min(max(float(x3), bx0), bx1), min(max(float(y3), by0), by1),
                    ),
                ))
        cleaned_cmds = clamped_cmds

    # Relocate closed ring M..Z plunge/closure seam to midpoint of longest straight/low-curvature segment (never < 90 deg corner!)
    start_pt, cleaned_cmds = _relocate_closed_ring_seam_mm(start_pt, cleaned_cmds)

    # Lock final command's endpoint identically to M's formatted pt coordinates so Z NEVER creates a micro-closing slit!
    def _fmt_pt_clamped(val_mm: float, lo_mm: Optional[float], hi_mm: Optional[float]) -> float:
        v_pt = round(float(val_mm) * PT_PER_MM, 2)
        if lo_mm is not None and hi_mm is not None and (hi_mm - lo_mm) > 0.1:
            lo_pt = math.ceil(lo_mm * PT_PER_MM * 100.0 - 1e-6) / 100.0
            hi_pt = math.floor(hi_mm * PT_PER_MM * 100.0 + 1e-6) / 100.0
            if lo_pt <= hi_pt:
                v_pt = min(max(v_pt, lo_pt), hi_pt)
        return v_pt

    cbx0 = clamp_bounds_mm[0] if clamp_bounds_mm is not None else None
    cby0 = clamp_bounds_mm[1] if clamp_bounds_mm is not None else None
    cbx1 = clamp_bounds_mm[2] if clamp_bounds_mm is not None else None
    cby1 = clamp_bounds_mm[3] if clamp_bounds_mm is not None else None

    sx_pt = _fmt_pt_clamped(start_pt[0], cbx0, cbx1)
    sy_pt = _fmt_pt_clamped(start_pt[1], cby0, cby1)
    parts: List[str] = [f"M {sx_pt:.2f} {sy_pt:.2f}"]
    n_c = 0
    n_l = 0
    last_idx = len(cleaned_cmds) - 1
    for ci, (op, args) in enumerate(cleaned_cmds):
        if op == "L":
            ex = sx_pt if ci == last_idx else _fmt_pt_clamped(args[0], cbx0, cbx1)
            ey = sy_pt if ci == last_idx else _fmt_pt_clamped(args[1], cby0, cby1)
            parts.append(f"L {ex:.2f} {ey:.2f}")
            n_l += 1
        else:
            x1, y1, x2, y2, x3, y3 = args
            p1x = _fmt_pt_clamped(x1, cbx0, cbx1)
            p1y = _fmt_pt_clamped(y1, cby0, cby1)
            p2x = _fmt_pt_clamped(x2, cbx0, cbx1)
            p2y = _fmt_pt_clamped(y2, cby0, cby1)
            p3x = sx_pt if ci == last_idx else _fmt_pt_clamped(x3, cbx0, cbx1)
            p3y = sy_pt if ci == last_idx else _fmt_pt_clamped(y3, cby0, cby1)
            parts.append(f"C {p1x:.2f} {p1y:.2f} {p2x:.2f} {p2y:.2f} {p3x:.2f} {p3y:.2f}")
            n_c += 1
    parts.append("Z")
    out_d = " ".join(parts)
    if not _verify_drag_blade or _ring_d_is_drag_blade_clean(out_d, acute_deg=34.0, micro_mm=0.33):
        return out_d, n_c, n_l

    # Per-subpath surgical drag-blade recovery: heal ONLY this offending ring (e.g. single razor-slit U-turn cap)
    # and refit smooth cubics so one tight contour NEVER poisons an entire multi-hole layer into polyline fallback!
    for h_acute, h_micro, h_fillet, h_rdp, r_err, r_seg in (
        (34.0, 0.36, 0.46, 0.06, max(float(max_err_mm), 0.22), max(float(min_seg_mm), 0.40)),
        (38.0, 0.42, 0.54, 0.12, max(float(max_err_mm), 0.28), max(float(min_seg_mm), 0.44)),
    ):
        h_pts = _harden_subpath(
            raw_pts_mm, True, acute_deg=h_acute, micro_mm=h_micro, fillet_mm=h_fillet, rdp_eps_mm=h_rdp
        )
        if len(h_pts) < 3:
            continue
        cand_d, cand_c, cand_l = _fit_ring_mm_to_cubic_d_pt(
            [(float(p[0]), float(p[1])) for p in h_pts],
            max_err_mm=r_err,
            corner_turn_deg=corner_turn_deg,
            window_mm=window_mm,
            min_seg_mm=r_seg,
            is_hole=is_hole,
            is_pinhole=is_pinhole,
            _verify_drag_blade=False,
            clamp_bounds_mm=clamp_bounds_mm,
        )
        if cand_d and _ring_d_is_drag_blade_clean(cand_d, acute_deg=34.0, micro_mm=0.33):
            return cand_d, cand_c, cand_l

    # Last-resort per-subpath hardened polygon fallback (only for this single ring, never other rings in the layer)
    for h_acute, h_micro, h_fillet, h_rdp in (
        (35.0, 0.36, 0.46, 0.08),
        (38.0, 0.40, 0.52, 0.14),
    ):
        h_pts = _harden_subpath(
            raw_pts_mm, True, acute_deg=h_acute, micro_mm=h_micro, fillet_mm=h_fillet, rdp_eps_mm=h_rdp
        )
        if len(h_pts) < 3:
            continue
        poly_d, poly_c, poly_l = _serialize_hardened_poly_ring_pt(h_pts)
        if poly_d and _ring_d_is_drag_blade_clean(poly_d, acute_deg=32.0, micro_mm=0.30):
            return poly_d, poly_c, poly_l
    return out_d, n_c, n_l


def shapely_geom_to_cubic_d_pt(
    geom_mm: Any,
    max_err_pt: float = 0.45,
    corner_deg: float = 55.0,
    window_mm: float = 1.05,
) -> Tuple[str, Dict[str, int]]:
    """Convert a millimeter Shapely Polygon/MultiPolygon into opposite-winding cubic SVG d (pt), holes first & outer last."""
    if geom_mm is None or geom_mm.is_empty:
        return "", {"subpaths": 0, "cmds": 0, "C_cmds": 0, "L_cmds": 0}
    geom_o = orient_geom_opposite_winding(geom_mm)
    polys = [geom_o] if isinstance(geom_o, Polygon) else [g for g in geom_o.geoms if isinstance(g, Polygon)]
    # Emit smaller/nested island polygons before larger enclosing polygons
    polys = sorted((p for p in polys if not p.is_empty and p.area >= 0.25), key=lambda p: float(p.area))
    total_holes = sum(len(p.interiors) for p in polys)
    max_err_mm = max(0.11, float(max_err_pt) * MM_PER_PT)
    if total_holes >= 25:
        max_err_mm = max(max_err_mm, 0.19)
    eff_corner_deg = max(48.0, float(corner_deg))
    eff_window_mm = max(0.85, float(window_mm))

    d_parts: List[str] = []
    n_sub = n_c_tot = n_l_tot = 0
    for poly in polys:
        outer_bounds_mm = poly.bounds
        valid_interiors: List[Tuple[float, float, float, Any, bool, bool]] = []
        for interior in poly.interiors:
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
            keep_h, is_pin, is_borderline = _classify_interior_hole_mm(hp, outer_bounds_mm)
            if not keep_h:
                continue
            c = hp.centroid
            valid_interiors.append((float(hp.area), float(c.x), float(c.y), interior, is_pin, is_borderline))

        # 1) Emit EVERY surviving interior hole FIRST (sorted smallest-to-largest) while sheet has full mat grip
        valid_interiors.sort(key=lambda item: (item[0], item[1], item[2]))
        for _area, _cx, _cy, interior, is_pin, is_borderline in valid_interiors:
            d_int, nci, nli = _fit_ring_mm_to_cubic_d_pt(
                list(interior.coords),
                max_err_mm=max_err_mm,
                corner_turn_deg=eff_corner_deg,
                window_mm=eff_window_mm,
                is_hole=True,
                is_pinhole=is_pin,
            )
            if not d_int:
                continue
            if is_borderline and not is_pin and not _fitted_hole_d_pt_passes_confetti_gate(d_int):
                continue
            d_parts.append(d_int)
            n_sub += 1
            n_c_tot += nci
            n_l_tot += nli

        # 2) Emit enclosing outer perimeter LAST (preserving exact opposite winding for fill-rule="nonzero")
        d_ext, nc, nl = _fit_ring_mm_to_cubic_d_pt(
            list(poly.exterior.coords),
            max_err_mm=max_err_mm,
            corner_turn_deg=eff_corner_deg,
            window_mm=eff_window_mm,
            is_hole=False,
            clamp_bounds_mm=outer_bounds_mm,
        )
        if d_ext:
            d_parts.append(d_ext)
            n_sub += 1
            n_c_tot += nc
            n_l_tot += nl
    return " ".join(d_parts), {
        "subpaths": n_sub,
        "cmds": n_c_tot + n_l_tot,
        "C_cmds": n_c_tot,
        "L_cmds": n_l_tot,
    }


def _geom_to_rings_mm(geom_mm: Any) -> List[Dict[str, Any]]:
    """Extract exterior/hole rings in mm from a Shapely Polygon/MultiPolygon."""
    if geom_mm is None or geom_mm.is_empty:
        return []
    polys = [geom_mm] if isinstance(geom_mm, Polygon) else [g for g in geom_mm.geoms if isinstance(g, Polygon)]
    out: List[Dict[str, Any]] = []
    for p in polys:
        if p.is_empty or p.area < 0.1:
            continue
        out.append({
            "exterior": [(float(x), float(y)) for x, y in p.exterior.coords],
            "holes": [[(float(x), float(y)) for x, y in h.coords] for h in p.interiors],
        })
    return out


def _sample_cubic_ring_mm(cmds: Sequence[Tuple[str, Tuple[float, ...]]], steps_per_cubic: int = 16) -> List[Tuple[float, float]]:
    """Sample analytical M/L/C/Z commands in mm into a dense closed polygon ring in mm."""
    pts: List[Tuple[float, float]] = []
    cx = cy = 0.0
    for op, args in cmds:
        if op == "M":
            cx, cy = args[0], args[1]
            pts.append((cx, cy))
        elif op == "L":
            nx, ny = args[0], args[1]
            pts.append((nx, ny))
            cx, cy = nx, ny
        elif op == "C":
            x1, y1, x2, y2, x3, y3 = args
            for s in range(1, steps_per_cubic + 1):
                t = s / float(steps_per_cubic)
                mt = 1.0 - t
                px = mt * mt * mt * cx + 3 * mt * mt * t * x1 + 3 * mt * t * t * x2 + t * t * t * x3
                py = mt * mt * mt * cy + 3 * mt * mt * t * y1 + 3 * mt * t * t * y2 + t * t * t * y3
                pts.append((px, py))
            cx, cy = x3, y3
    return pts


def _cmds_mm_to_d_pt(subpaths_cmds_mm: Sequence[Sequence[Tuple[str, Tuple[float, ...]]]]) -> str:
    """Serialize analytical M/L/C/Z millimeter command sequences directly to an SVG d string in pt."""
    parts: List[str] = []
    for cmds in subpaths_cmds_mm:
        for op, args in cmds:
            if op == "M":
                parts.append(f"M {args[0] * PT_PER_MM:.3f} {args[1] * PT_PER_MM:.3f}")
            elif op == "L":
                parts.append(f"L {args[0] * PT_PER_MM:.3f} {args[1] * PT_PER_MM:.3f}")
            elif op == "C":
                x1, y1, x2, y2, x3, y3 = args
                parts.append(
                    f"C {x1 * PT_PER_MM:.3f} {y1 * PT_PER_MM:.3f} "
                    f"{x2 * PT_PER_MM:.3f} {y2 * PT_PER_MM:.3f} "
                    f"{x3 * PT_PER_MM:.3f} {y3 * PT_PER_MM:.3f}"
                )
            elif op == "Z":
                parts.append("Z")
    return " ".join(parts)


def _ellipse_cmds_mm(cx: float, cy: float, rx: float, ry: float, ccw: bool = False) -> List[Tuple[str, Tuple[float, ...]]]:
    """Return exact 4-arc cubic Bezier commands for an ellipse (cw by default, or ccw for holes)."""
    kx = rx * _BEZIER_CIRCLE_K
    ky = ry * _BEZIER_CIRCLE_K
    if not ccw:
        return [
            ("M", (cx, cy - ry)),
            ("C", (cx + kx, cy - ry, cx + rx, cy - ky, cx + rx, cy)),
            ("C", (cx + rx, cy + ky, cx + kx, cy + ry, cx, cy + ry)),
            ("C", (cx - kx, cy + ry, cx - rx, cy + ky, cx - rx, cy)),
            ("C", (cx - rx, cy - ky, cx - kx, cy - ry, cx, cy - ry)),
            ("Z", ()),
        ]
    return [
        ("M", (cx, cy - ry)),
        ("C", (cx - kx, cy - ry, cx - rx, cy - ky, cx - rx, cy)),
        ("C", (cx - rx, cy + ky, cx - kx, cy + ry, cx, cy + ry)),
        ("C", (cx + kx, cy + ry, cx + rx, cy + ky, cx + rx, cy)),
        ("C", (cx + rx, cy - ky, cx + kx, cy - ry, cx, cy - ry)),
        ("Z", ()),
    ]


def _rect_cmds_mm(x0: float, y0: float, x1: float, y1: float, ccw: bool = False) -> List[Tuple[str, Tuple[float, ...]]]:
    """Return rectangle commands starting at the midpoint of its longest straight edge (180 deg flat plunge seam)."""
    w = float(x1) - float(x0)
    h = float(y1) - float(y0)
    use_cubic = max(abs(w), abs(h)) >= 0.60
    if abs(h) > abs(w):
        ym = 0.5 * (float(y0) + float(y1))
        mid = (float(x1), ym)
        if not ccw:
            corners = [(float(x1), float(y1)), (float(x0), float(y1)), (float(x0), float(y0)), (float(x1), float(y0))]
        else:
            corners = [(float(x1), float(y0)), (float(x0), float(y0)), (float(x0), float(y1)), (float(x1), float(y1))]
    else:
        xm = 0.5 * (float(x0) + float(x1))
        mid = (xm, float(y0))
        if not ccw:
            corners = [(float(x1), float(y0)), (float(x1), float(y1)), (float(x0), float(y1)), (float(x0), float(y0))]
        else:
            corners = [(float(x0), float(y0)), (float(x0), float(y1)), (float(x1), float(y1)), (float(x1), float(y0))]
    first_cmd = _straight_cubic_cmd_mm(mid, corners[0]) if use_cubic else ("L", corners[0])
    return [
        ("M", mid),
        first_cmd,
        ("L", corners[1]),
        ("L", corners[2]),
        ("L", corners[3]),
        ("L", mid),
        ("Z", ()),
    ]


def rings_mm_to_shapely_geom(rings_mm: Sequence[Dict[str, Any]]) -> Any:
    """Convert canonical contour-lattice rings_mm dicts into a valid Shapely Polygon/MultiPolygon."""
    polys: List[Polygon] = []
    for item in rings_mm or []:
        if not isinstance(item, dict):
            continue
        ext = item.get("exterior")
        if not isinstance(ext, (list, tuple)) or len(ext) < 3:
            continue
        holes = [
            [(float(pt[0]), float(pt[1])) for pt in h]
            for h in (item.get("holes") or [])
            if isinstance(h, (list, tuple)) and len(h) >= 3
        ]
        try:
            poly = Polygon([(float(pt[0]), float(pt[1])) for pt in ext], holes)
        except Exception:
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if isinstance(poly, Polygon) and not poly.is_empty and poly.area >= 0.25:
            polys.append(poly)
        elif hasattr(poly, "geoms"):
            for sub in poly.geoms:
                if isinstance(sub, Polygon) and not sub.is_empty and sub.area >= 0.25:
                    polys.append(sub)
    if not polys:
        return Polygon()
    return polys[0] if len(polys) == 1 else unary_union(polys)


def build_plane_from_rings_mm(
    name: str,
    rings_mm: Sequence[Dict[str, Any]],
    fill_hex: str,
    w_mm: float,
    h_mm: float,
    ppm: float = 5.0,
    bonding: str = "FOAM_TAPE",
    frame_clip_geom_mm: Optional[Any] = None,
    max_err_pt: float = 0.28,
    corner_deg: float = 45.0,
    window_mm: float = 0.85,
) -> Dict[str, Any]:
    """Direct Bezier bypass for precision procedural contour_lattices rings_mm (skips raster morphology)."""
    geom_mm = rings_mm_to_shapely_geom(rings_mm)
    canvas = Polygon([(0.0, 0.0), (float(w_mm), 0.0), (float(w_mm), float(h_mm)), (0.0, float(h_mm))])
    if not geom_mm.is_empty:
        geom_mm = geom_mm.intersection(canvas)
    if frame_clip_geom_mm is not None and not frame_clip_geom_mm.is_empty and not geom_mm.is_empty:
        geom_mm = geom_mm.intersection(frame_clip_geom_mm)
    if not geom_mm.is_valid:
        geom_mm = geom_mm.buffer(0)
    d_pt, _ = shapely_geom_to_cubic_d_pt(
        geom_mm, max_err_pt=float(max_err_pt), corner_deg=float(corner_deg), window_mm=float(window_mm)
    )
    return build_plane_artifact(
        name=name,
        geom_mm=geom_mm,
        fill_hex=fill_hex,
        w_mm=float(w_mm),
        h_mm=float(h_mm),
        ppm=float(ppm),
        d_pt=d_pt,
        bonding=bonding,
    )


def build_plane_artifact(
    name: str,
    geom_mm: Any,
    fill_hex: str,
    w_mm: float,
    h_mm: float,
    ppm: float = 5.0,
    d_pt: Optional[str] = None,
    pen_paths_mm: Optional[List[Dict[str, Any]]] = None,
    bonding: str = "FOAM_TAPE",
) -> Dict[str, Any]:
    """Package a millimeter CSG geometry into a unified plane artifact with cubic Bezier d_pt and 5-ppm mask."""
    if d_pt is None:
        d_pt, _ = shapely_geom_to_cubic_d_pt(geom_mm)
    mask = rasterize_svg_d_to_mask(d_pt, w_mm, h_mm, ppm=ppm)
    return {
        "name": name,
        "geom_mm": geom_mm,
        "rings_mm": _geom_to_rings_mm(geom_mm),
        "d_pt": d_pt,
        "mask": mask,
        "color": "#" + str(fill_hex).lstrip("#").upper(),
        "bonding": bonding,
        "pen_paths_mm": list(pen_paths_mm or []),
    }


# ---------------------------------------------------------------------------
# Analytical Aperture Builders (arch/oval/scalloped/circle/rect/heart/hexagon)
# ---------------------------------------------------------------------------

def _arch_hole_cmds_mm(x0: float, y0: float, x1: float, y1: float) -> List[Tuple[str, Tuple[float, ...]]]:
    """CCW arch aperture hole inside [x0, x1] x [y0, y1]."""
    w = x1 - x0
    rx = 0.5 * w
    ry = min(rx, 0.5 * (y1 - y0))
    cx = 0.5 * (x0 + x1)
    spring_y = y0 + ry
    kx = rx * _BEZIER_CIRCLE_K
    ky = ry * _BEZIER_CIRCLE_K
    # CCW: top-center -> left spring -> bottom-left -> bottom-right -> right spring -> top-center
    return [
        ("M", (cx, y0)),
        ("C", (cx - kx, y0, x0, spring_y - ky, x0, spring_y)),
        ("L", (x0, y1)),
        ("L", (x1, y1)),
        ("L", (x1, spring_y)),
        ("C", (x1, spring_y - ky, cx + kx, y0, cx, y0)),
        ("Z", ()),
    ]


def _heart_hole_cmds_mm(cx: float, cy: float, w: float, h: float) -> List[Tuple[str, Tuple[float, ...]]]:
    """CCW smooth cubic Bezier heart aperture starting at smooth right-lobe vertical tangent (180 deg seam)."""
    hw = 0.5 * w
    top_y = cy - 0.30 * h
    dip_y = cy - 0.14 * h
    bot_y = cy + 0.48 * h
    # CCW in SVG (y-down): right-lobe G1 apex -> top dip -> left lobe -> bottom tip -> right-lobe G1 apex
    return [
        ("M", (cx + hw, top_y)),
        ("C", (cx + hw, cy - 0.52 * h, cx + 0.18 * hw, cy - 0.52 * h, cx, dip_y)),
        ("C", (cx - 0.18 * hw, cy - 0.52 * h, cx - hw, cy - 0.52 * h, cx - hw, top_y)),
        ("C", (cx - hw, cy - 0.05 * h, cx - 0.65 * hw, cy + 0.20 * h, cx, bot_y)),
        ("C", (cx + 0.65 * hw, cy + 0.20 * h, cx + hw, cy - 0.05 * h, cx + hw, top_y)),
        ("Z", ()),
    ]


def _scalloped_hole_cmds_mm(cx: float, cy: float, rx: float, ry: float, lobes: int = 16) -> List[Tuple[str, Tuple[float, ...]]]:
    """CCW scalloped oval aperture starting on the smooth outer crest of lobe 0 (180 deg seam)."""
    lobe_amp = min(rx, ry) * 0.065
    base_rx = max(2.0, rx - lobe_amp)
    base_ry = max(2.0, ry - lobe_amp)
    eff_amp = min(lobe_amp, 0.45 * min(base_rx, base_ry))
    lobe_cubics: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for k in range(lobes):
        a0 = -2.0 * math.pi * k / lobes
        a1 = -2.0 * math.pi * (k + 1) / lobes
        p0 = np.array([cx + (base_rx - eff_amp) * math.cos(a0), cy + (base_ry - eff_amp) * math.sin(a0)], dtype=np.float64)
        p3 = np.array([cx + (base_rx - eff_amp) * math.cos(a1), cy + (base_ry - eff_amp) * math.sin(a1)], dtype=np.float64)
        # Outward control points create crisp rounded scallop arcs while keeping outermost crests <= (rx, ry)
        c1 = np.array([cx + (base_rx + eff_amp * 1.15) * math.cos(a0 + 0.35 * (a1 - a0)), cy + (base_ry + eff_amp * 1.15) * math.sin(a0 + 0.35 * (a1 - a0))], dtype=np.float64)
        c2 = np.array([cx + (base_rx + eff_amp * 1.15) * math.cos(a0 + 0.65 * (a1 - a0)), cy + (base_ry + eff_amp * 1.15) * math.sin(a0 + 0.65 * (a1 - a0))], dtype=np.float64)
        lobe_cubics.append((p0, c1, c2, p3))
    p0, c1, c2, p3 = lobe_cubics[0]
    (q0, r0, s), (r1, q2) = _de_casteljau_half_mm(p0, c1, c2, p3)
    cmds: List[Tuple[str, Tuple[float, ...]]] = [
        ("M", (float(s[0]), float(s[1]))),
        ("C", (float(r1[0]), float(r1[1]), float(q2[0]), float(q2[1]), float(p3[0]), float(p3[1]))),
    ]
    for _p0, lc1, lc2, lp3 in lobe_cubics[1:]:
        cmds.append(("C", (float(lc1[0]), float(lc1[1]), float(lc2[0]), float(lc2[1]), float(lp3[0]), float(lp3[1]))))
    cmds.append(("C", (float(q0[0]), float(q0[1]), float(r0[0]), float(r0[1]), float(s[0]), float(s[1]))))
    cmds.append(("Z", ()))
    return cmds


def _hexagon_hole_cmds_mm(cx: float, cy: float, r: float) -> List[Tuple[str, Tuple[float, ...]]]:
    """CCW regular hexagon aperture starting at an edge midpoint (180 deg flat seam)."""
    pts = [
        (cx + r * math.cos(-2.0 * math.pi * k / 6.0 - math.pi / 2.0),
         cy + r * math.sin(-2.0 * math.pi * k / 6.0 - math.pi / 2.0))
        for k in range(6)
    ]
    mid = (0.5 * (pts[0][0] + pts[1][0]), 0.5 * (pts[0][1] + pts[1][1]))
    first_cmd = _straight_cubic_cmd_mm(mid, pts[1]) if float(r) >= 0.60 else ("L", pts[1])
    cmds: List[Tuple[str, Tuple[float, ...]]] = [("M", mid), first_cmd]
    for p in pts[2:]:
        cmds.append(("L", p))
    cmds.append(("L", pts[0]))
    cmds.append(("L", mid))
    cmds.append(("Z", ()))
    return cmds


def build_aperture_frame(
    shape: str,
    w_mm: float,
    h_mm: float,
    inset_mm: float = 10.0,
    fill_hex: str = "#EFE3C8",
    ppm: float = 5.0,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an analytical millimeter frame sheet with cubic Bezier aperture cutout."""
    sh = str(shape or "arch").strip().lower()
    w = float(w_mm)
    h = float(h_mm)
    ins = max(4.5, min(float(inset_mm), 0.38 * min(w, h)))
    x0, y0, x1, y1 = ins, ins, w - ins, h - ins
    cx, cy = 0.5 * w, 0.5 * h

    outer_cmds = _rect_cmds_mm(0.0, 0.0, w, h, ccw=False)
    if sh == "oval":
        hole_cmds = _ellipse_cmds_mm(cx, cy, 0.5 * (x1 - x0), 0.5 * (y1 - y0), ccw=True)
    elif sh == "circle":
        r = 0.5 * min(x1 - x0, y1 - y0)
        hole_cmds = _ellipse_cmds_mm(cx, cy, r, r, ccw=True)
    elif sh == "scalloped":
        hole_cmds = _scalloped_hole_cmds_mm(cx, cy, 0.5 * (x1 - x0), 0.5 * (y1 - y0), lobes=16)
    elif sh == "rect":
        hole_cmds = _rect_cmds_mm(x0, y0, x1, y1, ccw=True)
    elif sh == "heart":
        hole_cmds = _heart_hole_cmds_mm(cx, cy, x1 - x0, y1 - y0)
    elif sh == "hexagon":
        r = 0.5 * min(x1 - x0, y1 - y0)
        hole_cmds = _hexagon_hole_cmds_mm(cx, cy, r)
    else:
        sh = "arch"
        hole_cmds = _arch_hole_cmds_mm(x0, y0, x1, y1)

    outer_poly = Polygon(_sample_cubic_ring_mm(outer_cmds))
    hole_poly = Polygon(_sample_cubic_ring_mm(hole_cmds))
    if not hole_poly.is_valid:
        hole_poly = hole_poly.buffer(0)
    frame_geom = outer_poly.difference(hole_poly)
    # Emit interior aperture cutout FIRST, enclosing outer frame perimeter LAST
    d_pt = _cmds_mm_to_d_pt([hole_cmds, outer_cmds])
    return build_plane_artifact(
        name=name or f"Frame_{sh}",
        geom_mm=frame_geom,
        fill_hex=fill_hex,
        w_mm=w,
        h_mm=h,
        ppm=ppm,
        d_pt=d_pt,
        bonding="FOAM_TAPE",
    )


def arch_aperture(w_mm: float, h_mm: float, inset_mm: float = 10.0, fill_hex: str = "#EFE3C8", ppm: float = 5.0) -> Dict[str, Any]:
    return build_aperture_frame("arch", w_mm, h_mm, inset_mm=inset_mm, fill_hex=fill_hex, ppm=ppm)


def oval_aperture(w_mm: float, h_mm: float, inset_mm: float = 10.0, fill_hex: str = "#EFE3C8", ppm: float = 5.0) -> Dict[str, Any]:
    return build_aperture_frame("oval", w_mm, h_mm, inset_mm=inset_mm, fill_hex=fill_hex, ppm=ppm)


def scalloped_aperture(w_mm: float, h_mm: float, inset_mm: float = 10.0, fill_hex: str = "#EFE3C8", ppm: float = 5.0) -> Dict[str, Any]:
    return build_aperture_frame("scalloped", w_mm, h_mm, inset_mm=inset_mm, fill_hex=fill_hex, ppm=ppm)


def circle_aperture(w_mm: float, h_mm: float, inset_mm: float = 10.0, fill_hex: str = "#EFE3C8", ppm: float = 5.0) -> Dict[str, Any]:
    return build_aperture_frame("circle", w_mm, h_mm, inset_mm=inset_mm, fill_hex=fill_hex, ppm=ppm)


def rect_aperture(w_mm: float, h_mm: float, inset_mm: float = 10.0, fill_hex: str = "#EFE3C8", ppm: float = 5.0) -> Dict[str, Any]:
    return build_aperture_frame("rect", w_mm, h_mm, inset_mm=inset_mm, fill_hex=fill_hex, ppm=ppm)


def heart_aperture(w_mm: float, h_mm: float, inset_mm: float = 10.0, fill_hex: str = "#EFE3C8", ppm: float = 5.0) -> Dict[str, Any]:
    return build_aperture_frame("heart", w_mm, h_mm, inset_mm=inset_mm, fill_hex=fill_hex, ppm=ppm)


def hexagon_aperture(w_mm: float, h_mm: float, inset_mm: float = 10.0, fill_hex: str = "#EFE3C8", ppm: float = 5.0) -> Dict[str, Any]:
    return build_aperture_frame("hexagon", w_mm, h_mm, inset_mm=inset_mm, fill_hex=fill_hex, ppm=ppm)


# ---------------------------------------------------------------------------
# Analytical Scenic & Structural Builders
# ---------------------------------------------------------------------------

def hanging_ornament_baubles(
    w_mm: float,
    h_mm: float,
    baubles: Sequence[Dict[str, Any]],
    top_rail_y_mm: float = 8.0,
    cord_w_mm: float = 1.6,
    fill_hex: str = "#D4A94E",
    ppm: float = 5.0,
) -> Dict[str, Any]:
    """Build analytical hanging baubles suspended from a top rabbet rail by >= 1.6 mm cords."""
    w, h = float(w_mm), float(h_mm)
    cw = max(1.45, float(cord_w_mm))
    parts = [Polygon([(0.0, 0.0), (w, 0.0), (w, float(top_rail_y_mm)), (0.0, float(top_rail_y_mm))])]
    for b in baubles:
        bx = float(b.get("cx_mm", 0.5 * w))
        by = float(b.get("cy_mm", 0.28 * h))
        br = max(3.5, float(b.get("radius_mm", 7.0)))
        cord = Polygon([
            (bx - 0.5 * cw, 0.0),
            (bx + 0.5 * cw, 0.0),
            (bx + 0.5 * cw, by),
            (bx - 0.5 * cw, by),
        ])
        cap = Polygon([
            (bx - 0.35 * br, by - br - 1.5),
            (bx + 0.35 * br, by - br - 1.5),
            (bx + 0.35 * br, by - br + 1.5),
            (bx - 0.35 * br, by - br + 1.5),
        ])
        orb = Polygon(_sample_cubic_ring_mm(_ellipse_cmds_mm(bx, by, br, br, ccw=False)))
        inner_r = float(b.get("inner_cutout_mm", 0.0))
        if inner_r >= 1.8 and (br - inner_r) >= 1.8:
            inner_orb = Polygon(_sample_cubic_ring_mm(_ellipse_cmds_mm(bx, by, inner_r, inner_r, ccw=False)))
            orb = orb.difference(inner_orb)
        parts.extend([cord, cap, orb])
    geom = unary_union(parts).intersection(Polygon([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]))
    return build_plane_artifact("Hanging_Baubles", geom, fill_hex, w, h, ppm=ppm)


def celestial_backdrop_or_cutout(
    w_mm: float,
    h_mm: float,
    kind: str = "crescent_moon",
    cx_mm: Optional[float] = None,
    cy_mm: Optional[float] = None,
    radius_mm: float = 14.0,
    as_cutout_in_sheet: bool = False,
    fill_hex: str = "#F7E49C",
    ppm: float = 5.0,
) -> Dict[str, Any]:
    """Build analytical crescent moon, sun, or star silhouette or aperture cutout in mm."""
    w, h = float(w_mm), float(h_mm)
    cx = float(cx_mm) if cx_mm is not None else 0.72 * w
    cy = float(cy_mm) if cy_mm is not None else 0.26 * h
    r = max(3.0, float(radius_mm))
    k = str(kind or "crescent_moon").strip().lower()

    if k == "crescent_moon":
        outer = Polygon(_sample_cubic_ring_mm(_ellipse_cmds_mm(cx, cy, r, r)))
        bite = Polygon(_sample_cubic_ring_mm(_ellipse_cmds_mm(cx + 0.42 * r, cy - 0.14 * r, 0.84 * r, 0.84 * r)))
        cel_geom = outer.difference(bite)
    elif k == "star":
        pts = []
        for idx in range(10):
            ang = -math.pi / 2.0 + idx * math.pi / 5.0
            rad = r if idx % 2 == 0 else 0.46 * r
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        cel_geom = Polygon(pts)
    else:
        cel_geom = Polygon(_sample_cubic_ring_mm(_ellipse_cmds_mm(cx, cy, r, r)))

    canvas = Polygon([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    if as_cutout_in_sheet:
        geom = canvas.difference(cel_geom)
    else:
        # Anchor floating celestial body to top/side rabbet only if it's a cut layer, else appliqué
        geom = cel_geom.intersection(canvas)
    return build_plane_artifact(
        f"Celestial_{k}",
        geom,
        fill_hex,
        w,
        h,
        ppm=ppm,
        bonding="FOAM_TAPE" if as_cutout_in_sheet else "FLAT_GLUE",
    )


def architectural_elements(
    w_mm: float,
    h_mm: float,
    elements: Sequence[Dict[str, Any]],
    fill_hex: str = "#28374E",
    ppm: float = 5.0,
    name: str = "Architectural_Plane",
) -> Dict[str, Any]:
    """Build analytical rolling Bezier hills, gables, windows/mullions, mantels, and pine trees."""
    w, h = float(w_mm), float(h_mm)
    canvas = Polygon([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    solids: List[Any] = []
    cutouts: List[Any] = []

    for el in elements:
        etype = str(el.get("type", "rolling_hill")).strip().lower()
        if etype == "rolling_hill":
            y_left = float(el.get("y_left_mm", 0.65 * h))
            y_right = float(el.get("y_right_mm", 0.68 * h))
            crest_y = float(el.get("crest_y_mm", 0.56 * h))
            crest_x = float(el.get("crest_x_mm", 0.5 * w))
            cmds = [
                ("M", (0.0, y_left)),
                ("C", (0.33 * crest_x, y_left, 0.66 * crest_x, crest_y, crest_x, crest_y)),
                ("C", (crest_x + 0.34 * (w - crest_x), crest_y, crest_x + 0.67 * (w - crest_x), y_right, w, y_right)),
                ("L", (w, h)),
                ("L", (0.0, h)),
                ("Z", ()),
            ]
            solids.append(Polygon(_sample_cubic_ring_mm(cmds)))
        elif etype == "gable":
            gx0 = float(el.get("x0_mm", 0.20 * w))
            gx1 = float(el.get("x1_mm", 0.80 * w))
            eave_y = float(el.get("eave_y_mm", 0.52 * h))
            peak_y = float(el.get("peak_y_mm", 0.28 * h))
            base_y = float(el.get("base_y_mm", h))
            gx_mid = 0.5 * (gx0 + gx1)
            solids.append(Polygon([(gx0, eave_y), (gx_mid, peak_y), (gx1, eave_y), (gx1, base_y), (gx0, base_y)]))
        elif etype == "window":
            wx0 = float(el.get("x0_mm", 0.35 * w))
            wy0 = float(el.get("y0_mm", 0.40 * h))
            wx1 = float(el.get("x1_mm", 0.65 * w))
            wy1 = float(el.get("y1_mm", 0.72 * h))
            mullion = max(1.5, float(el.get("mullion_mm", 1.8)))
            cols = max(1, int(el.get("cols", 2)))
            rows = max(1, int(el.get("rows", 2)))
            win_box = Polygon([(wx0, wy0), (wx1, wy0), (wx1, wy1), (wx0, wy1)])
            cutouts.append(win_box)
            # Re-add sturdy mullions >= 1.5mm
            for ci in range(1, cols):
                mx = wx0 + (wx1 - wx0) * (ci / float(cols))
                solids.append(Polygon([
                    (mx - 0.5 * mullion, wy0), (mx + 0.5 * mullion, wy0),
                    (mx + 0.5 * mullion, wy1), (mx - 0.5 * mullion, wy1),
                ]))
            for ri in range(1, rows):
                my = wy0 + (wy1 - wy0) * (ri / float(rows))
                solids.append(Polygon([
                    (wx0, my - 0.5 * mullion), (wx1, my - 0.5 * mullion),
                    (wx1, my + 0.5 * mullion), (wx0, my + 0.5 * mullion),
                ]))
        elif etype == "mantel":
            mx0 = float(el.get("x0_mm", 0.15 * w))
            mx1 = float(el.get("x1_mm", 0.85 * w))
            my0 = float(el.get("y0_mm", 0.55 * h))
            shelf_h = max(4.0, float(el.get("shelf_h_mm", 6.0)))
            solids.append(Polygon([(mx0, my0), (mx1, my0), (mx1, my0 + shelf_h), (mx0, my0 + shelf_h)]))
            leg_w = max(4.0, float(el.get("leg_w_mm", 8.0)))
            solids.append(Polygon([(mx0 + 2.0, my0 + shelf_h), (mx0 + 2.0 + leg_w, my0 + shelf_h), (mx0 + 2.0 + leg_w, h), (mx0 + 2.0, h)]))
            solids.append(Polygon([(mx1 - 2.0 - leg_w, my0 + shelf_h), (mx1 - 2.0, my0 + shelf_h), (mx1 - 2.0, h), (mx1 - 2.0 - leg_w, h)]))
        elif etype == "pine":
            px = float(el.get("cx_mm", 0.25 * w))
            base_y = float(el.get("base_y_mm", 0.88 * h))
            tree_h = float(el.get("height_mm", 34.0))
            tree_w = float(el.get("width_mm", 18.0))
            tiers = max(2, int(el.get("tiers", 3)))
            trunk_w = max(2.2, 0.16 * tree_w)
            solids.append(Polygon([
                (px - 0.5 * trunk_w, base_y - 0.25 * tree_h),
                (px + 0.5 * trunk_w, base_y - 0.25 * tree_h),
                (px + 0.5 * trunk_w, base_y + 2.0),
                (px - 0.5 * trunk_w, base_y + 2.0),
            ]))
            for ti in range(tiers):
                frac_top = 1.0 - (ti * 0.24)
                frac_bot = frac_top - 0.42
                ty_top = base_y - frac_top * tree_h
                ty_bot = base_y - max(0.14, frac_bot) * tree_h
                tw_half = 0.5 * tree_w * (0.55 + 0.22 * ti)
                solids.append(Polygon([(px, ty_top), (px + tw_half, ty_bot), (px - tw_half, ty_bot)]))

    if not solids:
        geom = Polygon()
    else:
        geom = unary_union([s.buffer(0) if not s.is_valid else s for s in solids])
        if cutouts:
            cut_u = unary_union([c.buffer(0) if not c.is_valid else c for c in cutouts])
            geom = geom.difference(cut_u).union(
                unary_union([s for s, el in zip(solids, elements) if str(el.get("type", "")).lower() == "window"])
            )
            # Re-apply window mullions cleanly
            mullion_parts = [
                Polygon([
                    (float(el.get("x0_mm", 0.35 * w)) + (float(el.get("x1_mm", 0.65 * w)) - float(el.get("x0_mm", 0.35 * w))) * (ci / float(max(1, int(el.get("cols", 2)))) ) - 0.5 * max(1.5, float(el.get("mullion_mm", 1.8))), float(el.get("y0_mm", 0.40 * h))),
                    (float(el.get("x0_mm", 0.35 * w)) + (float(el.get("x1_mm", 0.65 * w)) - float(el.get("x0_mm", 0.35 * w))) * (ci / float(max(1, int(el.get("cols", 2)))) ) + 0.5 * max(1.5, float(el.get("mullion_mm", 1.8))), float(el.get("y0_mm", 0.40 * h))),
                    (float(el.get("x0_mm", 0.35 * w)) + (float(el.get("x1_mm", 0.65 * w)) - float(el.get("x0_mm", 0.35 * w))) * (ci / float(max(1, int(el.get("cols", 2)))) ) + 0.5 * max(1.5, float(el.get("mullion_mm", 1.8))), float(el.get("y1_mm", 0.72 * h))),
                    (float(el.get("x0_mm", 0.35 * w)) + (float(el.get("x1_mm", 0.65 * w)) - float(el.get("x0_mm", 0.35 * w))) * (ci / float(max(1, int(el.get("cols", 2)))) ) - 0.5 * max(1.5, float(el.get("mullion_mm", 1.8))), float(el.get("y1_mm", 0.72 * h))),
                ])
                for el in elements if str(el.get("type", "")).lower() == "window"
                for ci in range(1, max(1, int(el.get("cols", 2))))
            ]
            if mullion_parts:
                geom = geom.union(unary_union(mullion_parts))
        geom = geom.intersection(canvas)
    return build_plane_artifact(name, geom, fill_hex, w, h, ppm=ppm)


# ---------------------------------------------------------------------------
# Typography Plaque (shadowbox_framed, photo_shadowbox, led_lightbox, diecut)
# ---------------------------------------------------------------------------

def typography_plaque(
    text: str,
    w_mm: float,
    h_mm: float,
    mode: str = "shadowbox_framed",
    style: str = "cut_welded",
    frame_inset_mm: float = 10.0,
    plaque_fill_hex: str = "#EFE3C8",
    letter_fill_hex: str = "#1B2A4A",
    pen_color_hex: str = "#000101",
    ppm: float = 5.0,
    host_layer_idx: int = 0,
) -> Dict[str, Any]:
    """Build a rabbet/bottom-cradled typography plaque with TrueType welded cut letters OR 0.40 mm Joy Pen lettering.

    Supports shadowbox_framed, photo_shadowbox, led_lightbox, and die-cut modes.
    """
    clean_text = (text or "").strip()
    if not clean_text:
        raise ValueError("typography_plaque requires non-empty text.")
    w, h = float(w_mm), float(h_mm)
    ins = max(4.5, float(frame_inset_mm)) if mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox") else 4.0
    banner_h = min(max(18.0, 0.16 * h), 34.0)
    y_top = h - banner_h - max(2.0, 0.35 * ins)
    # Rabbet-cradled ribbon spans full width [0, w] so it anchors cleanly into left/right frame rabbets
    plaque_geom = Polygon([
        (0.0, y_top),
        (w, y_top),
        (w, h),
        (0.0, h),
    ])
    plaque_art = build_plane_artifact(
        "Typography_Plaque_Backer",
        plaque_geom,
        plaque_fill_hex,
        w,
        h,
        ppm=ppm,
        bonding="FOAM_TAPE",
    )

    if style == "joy_pen":
        _, snapped_hex = snap_to_joy_xtra_pen_hex(pen_color_hex)
        box_w = max(20.0, w - 2.0 * ins - 6.0)
        box_h = max(8.0, banner_h - 4.0)
        polylines_mm = hershey_text_to_polylines(
            clean_text,
            x0_mm=0.5 * (w - box_w),
            y0_mm=y_top + 2.0,
            box_w_mm=box_w,
            box_h_mm=box_h,
        )
        pen_entry = {
            "host_layer_idx": int(host_layer_idx),
            "color": snapped_hex,
            "width_mm": 0.40,
            "stroke_width_pt": JOY_XTRA_FINE_PEN_WIDTH_PT,
            "polylines_mm": [[(float(x), float(y)) for x, y in pl] for pl in polylines_mm],
            "polylines_px": [[(float(x) * ppm, float(y) * ppm) for x, y in pl] for pl in polylines_mm],
        }
        plaque_art["pen_paths_mm"] = [pen_entry]
        return {
            "mode": mode,
            "style": "joy_pen",
            "plaque": plaque_art,
            "letters": None,
            "pen_draw_paths": [pen_entry],
        }

    # TrueType welded cut lettering via layered_text_welder_v2 + high-res 16-ppm SDF vectorization
    target_txt_w = max(36.0, w - 2.0 * ins - 4.0)
    txt_mask = _render_clean_text_mask(
        [clean_text],
        target_w_mm=target_txt_w,
        ppm=ppm,
        halo_step_mm=2.0,
        n_halos=1,
    )
    th, tw = txt_mask.shape
    txt_w_mm = tw / float(ppm)
    txt_h_mm = th / float(ppm)
    ox_mm = 0.5 * (w - txt_w_mm)
    oy_mm = y_top + max(1.0, 0.5 * (banner_h - txt_h_mm))
    letter_sdf = condition_organic_silhouette_16ppm(
        txt_mask,
        txt_w_mm,
        txt_h_mm,
        src_ppm=ppm,
        target_ppm=16.0,
        min_neck_mm=1.02,
        min_island_mm2=1.05,
        anchor_to_bottom_or_frame=False,
        allow_applique_islands=True,
    )
    letter_geom = shp_translate(letter_sdf["geom_mm"], xoff=ox_mm, yoff=oy_mm)
    letter_geom = letter_geom.intersection(Polygon([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]))
    letter_art = build_plane_artifact(
        "Typography_Cut_Letters",
        letter_geom,
        letter_fill_hex,
        w,
        h,
        ppm=ppm,
        bonding="FLAT_GLUE",
    )
    guides = extract_placement_guide_polylines(letter_art["mask"], ppm, host_layer_idx=host_layer_idx)
    plaque_art["pen_paths_mm"] = guides
    return {
        "mode": mode,
        "style": "cut_welded",
        "plaque": plaque_art,
        "letters": letter_art,
        "pen_draw_paths": guides,
    }


# ---------------------------------------------------------------------------
# High-Res (16.0 ppm) SDF Organic Hero Silhouette Conditioner
# ---------------------------------------------------------------------------

def _count_clean_interior_holes(mask_bool: np.ndarray, ppm: float, min_area_mm2: float = 8.0, min_width_mm: float = 2.2) -> int:
    """Count enclosed interior cutouts meeting clean window dimensions (>= min_area_mm2 and >= min_width_mm)."""
    inv = (~np.asarray(mask_bool, dtype=bool)).astype(np.uint8)
    nh, cc, st, _ = cv2.connectedComponentsWithStats(np.pad(inv, 1, mode="constant", constant_values=1), connectivity=4)
    if nh <= 2:
        return 0
    ext = int(cc[0, 0])
    cc = cc[1:-1, 1:-1]
    p2 = max(float(ppm) * float(ppm), 1e-6)
    cnt = 0
    for lb in range(1, nh):
        if lb == ext:
            continue
        if float(st[lb, cv2.CC_STAT_AREA]) / p2 < float(min_area_mm2):
            continue
        x = max(0, int(st[lb, cv2.CC_STAT_LEFT]) - 1)
        y = max(0, int(st[lb, cv2.CC_STAT_TOP]) - 1)
        w = int(st[lb, cv2.CC_STAT_WIDTH])
        h = int(st[lb, cv2.CC_STAT_HEIGHT])
        sub = (cc[y : y + h, x : x + w] == lb).astype(np.uint8)
        dt = cv2.distanceTransform(np.pad(sub, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        if (2.0 * float(dt.max()) / max(float(ppm), 1e-6)) >= float(min_width_mm):
            cnt += 1
    return cnt


def _sdf_subpixel_rings_mm(mask_bool: np.ndarray, target_ppm: float = 16.0, smooth_sigma_mm: float = 0.22) -> List[Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]]]:
    """Evaluate Gaussian-smoothed SDF at target_ppm and extract sub-pixel zero-isocontour rings while preserving clean window holes."""
    m_full = np.asarray(mask_bool, dtype=bool)
    ys_nz, xs_nz = np.nonzero(m_full)
    if len(ys_nz) == 0:
        return []
    H_full, W_full = m_full.shape[:2]
    ppm_f = float(target_ppm)
    roi_pad = max(8, int(math.ceil(3.5 * ppm_f)))
    ry0 = max(0, int(ys_nz.min()) - roi_pad)
    ry1 = min(H_full, int(ys_nz.max()) + 1 + roi_pad)
    rx0 = max(0, int(xs_nz.min()) - roi_pad)
    rx1 = min(W_full, int(xs_nz.max()) + 1 + roi_pad)
    if (ry1 - ry0) * (rx1 - rx0) < int(0.75 * H_full * W_full):
        m = m_full[ry0:ry1, rx0:rx1]
    else:
        ry0, rx0 = 0, 0
        m = m_full

    pad = 4
    mp = np.pad(m, pad, mode="constant", constant_values=False)
    mp_u8 = np.ascontiguousarray(mp, dtype=np.uint8)
    inv_u8 = np.ascontiguousarray(~mp, dtype=np.uint8)
    d_in = cv2.distanceTransform(mp_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    d_out = cv2.distanceTransform(inv_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    sdf = (d_in - d_out).astype(np.float32)

    orig_clean_holes = _count_clean_interior_holes(m, target_ppm)
    # Use gentler SDF smoothing whenever clean architectural windows/cutouts exist so corners stay crisp & unpinched
    eff_sigma_mm = min(float(smooth_sigma_mm), 0.14) if orig_clean_holes > 0 else float(smooth_sigma_mm)
    sdf_base = gaussian_filter(sdf, sigma=max(0.3, eff_sigma_mm * ppm_f))

    # Curvature-adaptive corner-preserving SDF blend: preserve crisp convex outer vertices (<120 deg with >=1.2mm
    # solid neck backing: pine tips, rock corners, castle crenellations, botanical tips) at ~0.09mm sigma while
    # keeping smooth organic curves and diagonal edges silky smooth at eff_sigma_mm!
    if eff_sigma_mm > 0.11:
        sdf_crisp = gaussian_filter(sdf, sigma=max(0.25, min(eff_sigma_mm, 0.09) * ppm_f))
        sdf_macro = gaussian_filter(sdf, sigma=max(0.5, 0.40 * ppm_f))
        corner_dev_mm = (sdf_crisp - sdf_macro) / max(ppm_f, 1e-6)
        r_neck = max(1, int(round(1.8 * ppm_f)))
        k_neck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_neck + 1, 2 * r_neck + 1))
        has_solid_neck = cv2.dilate(d_in, k_neck) >= (0.60 * ppm_f)
        w_convex = np.clip((corner_dev_mm - 0.065) / 0.055, 0.0, 1.0) * has_solid_neck
        w_concave = np.clip((-corner_dev_mm - 0.080) / 0.055, 0.0, 1.0) * has_solid_neck
        w_crisp = gaussian_filter(
            np.maximum(w_convex, 0.85 * w_concave).astype(np.float32),
            sigma=max(0.25, 0.14 * ppm_f),
        )
        w_crisp = np.clip(w_crisp, 0.0, 1.0)
        sdf_sm = (1.0 - w_crisp) * sdf_base + w_crisp * sdf_crisp
    else:
        sdf_sm = sdf_base
    iso_b = sdf_sm >= 0.0
    if orig_clean_holes > 0:
        # Guard against Gaussian blur pinching thin walls around crisp arched/rectangular windows
        post_holes = _count_clean_interior_holes(iso_b[pad:-pad, pad:-pad], target_ppm)
        if post_holes < orig_clean_holes:
            for retry_sig in (0.09, 0.05):
                sdf_try = gaussian_filter(sdf, sigma=max(0.25, retry_sig * float(target_ppm)))
                iso_try = sdf_try >= 0.0
                if _count_clean_interior_holes(iso_try[pad:-pad, pad:-pad], target_ppm) >= orig_clean_holes:
                    sdf_sm = sdf_try
                    iso_b = iso_try
                    break
            else:
                sdf_sm = sdf
                iso_b = mp
    iso = iso_b.astype(np.uint8) * 255
    contours, hierarchy = cv2.findContours(iso, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return []
    hier = hierarchy[0]
    inv_ppm = 1.0 / float(target_ppm)
    h_s, w_s = sdf_sm.shape

    def _subpixel_pts(cnt: np.ndarray) -> List[Tuple[float, float]]:
        raw = cnt[:, 0, :].astype(np.float64)
        xs = raw[:, 0]
        ys = raw[:, 1]
        ix = np.clip(np.rint(xs).astype(np.intp), 1, w_s - 2)
        iy = np.clip(np.rint(ys).astype(np.intp), 1, h_s - 2)
        gx = 0.5 * (sdf_sm[iy, ix + 1] - sdf_sm[iy, ix - 1]).astype(np.float64)
        gy = 0.5 * (sdf_sm[iy + 1, ix] - sdf_sm[iy - 1, ix]).astype(np.float64)
        gn2 = gx * gx + gy * gy
        valid = gn2 > 1e-6
        step = np.zeros_like(xs)
        if np.any(valid):
            step[valid] = np.clip(-sdf_sm[iy[valid], ix[valid]].astype(np.float64) / gn2[valid], -0.6, 0.6)
        sx = (xs + step * gx - float(pad) + float(rx0)) * inv_ppm
        sy = (ys + step * gy - float(pad) + float(ry0)) * inv_ppm
        pts = list(zip(sx.tolist(), sy.tolist()))
        if len(pts) >= 12:
            try:
                ls = LineString(pts + [pts[0]]).simplify(0.038, preserve_topology=False)
                simp = list(ls.coords)
                if len(simp) >= 4:
                    pts = [(float(px), float(py)) for px, py in simp[:-1]]
            except Exception:
                pass
        return pts

    rings: List[Tuple[List[Tuple[float, float]], List[List[Tuple[float, float]]]]] = []
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1 or len(cnt) < 3:
            continue
        ext = _subpixel_pts(cnt)
        if len(ext) < 3:
            continue
        holes: List[List[Tuple[float, float]]] = []
        ch = hier[idx][2]
        while ch != -1:
            if len(contours[ch]) >= 3:
                h_pts = _subpixel_pts(contours[ch])
                if len(h_pts) >= 3:
                    holes.append(h_pts)
            ch = hier[ch][0]
        rings.append((ext, holes))
    return rings


def _prep_geom_mm(geom_mm: Any, tol_mm: float = 0.05, grid_mm: float = 0.0) -> Any:
    """Simplify and validate millimeter geometry to prevent GEOS MCIndexNoder stalls without mixed-PrecisionModel faults."""
    if geom_mm is None or geom_mm.is_empty:
        return geom_mm
    g = geom_mm.simplify(float(tol_mm), preserve_topology=True) if float(tol_mm) > 0.0 else geom_mm
    if not g.is_valid:
        g = g.buffer(0)
    if float(grid_mm) > 0.0:
        try:
            g = set_precision(g, float(grid_mm), mode="pointwise")
            if not g.is_valid:
                g = g.buffer(0)
        except Exception:
            if not g.is_valid:
                g = g.buffer(0)
    return g


def _safe_diff_mm(a: Any, b: Any) -> Any:
    """Topology-safe Shapely difference with synchronized precision fallback."""
    if a is None or a.is_empty or b is None or b.is_empty:
        return a
    try:
        return a.difference(b)
    except Exception:
        try:
            a_c = set_precision(a.buffer(0), 0.01)
            b_c = set_precision(b.buffer(0), 0.01)
            return a_c.difference(b_c)
        except Exception:
            return a


def _safe_union_mm(geoms: Sequence[Any]) -> Any:
    """Topology-safe Shapely unary_union with synchronized precision fallback."""
    items = [g for g in geoms if g is not None and not getattr(g, "is_empty", True)]
    if not items:
        return Polygon()
    if len(items) == 1:
        return items[0]
    try:
        return unary_union(items)
    except Exception:
        cleaned = [set_precision(g.buffer(0), 0.01) for g in items]
        return unary_union(cleaned)


def _poly_parts(geom_mm: Any, min_area_mm2: float = 0.5) -> List[Polygon]:
    """Return valid Polygon parts of a Shapely geometry meeting min_area_mm2."""
    if geom_mm is None or geom_mm.is_empty:
        return []
    if isinstance(geom_mm, Polygon):
        return [geom_mm] if geom_mm.area >= float(min_area_mm2) else []
    return [g for g in getattr(geom_mm, "geoms", ()) if isinstance(g, Polygon) and g.area >= float(min_area_mm2)]


def _extract_clean_window_holes_mm(geom: Any, min_area_mm2: float = 8.0, min_width_mm: float = 2.2) -> List[Polygon]:
    """Extract clean interior window cutouts (>= min_area_mm2 and >= min_width_mm wide) from a Shapely geometry."""
    holes: List[Polygon] = []
    half_w = 0.5 * float(min_width_mm)
    for part in _poly_parts(geom, 1.0):
        for ring in part.interiors:
            try:
                hp = Polygon(ring)
                if not hp.is_valid:
                    hp = hp.buffer(0)
                if hp.is_empty or hp.area < float(min_area_mm2):
                    continue
                if not hp.buffer(-half_w).is_empty:
                    holes.append(hp)
            except Exception:
                continue
    return holes


def _heal_subkerf_and_ring_hazards_mm(
    geom_mm: Any,
    *,
    min_wall_mm: float = 1.20,
    min_self_gap_mm: float = 0.44,
) -> Any:
    """Prevent 16-ppm SDF vectorization from introducing sub-1.18mm ring-pinch tears or sub-0.44mm contour kisses that trigger polyline fallback."""
    if geom_mm is None or geom_mm.is_empty:
        return geom_mm
    geom_mm = _prep_geom_mm(geom_mm, 0.04, 0.01)
    parts = _poly_parts(geom_mm, 0.25)
    if not parts:
        return geom_mm

    rebuilt_parts: List[Polygon] = []
    for idx_p, p in enumerate(parts):
        if not p.is_valid:
            p = p.buffer(0)
        if p.is_empty:
            continue
        p_ext = Polygon(p.exterior)
        if not p_ext.is_valid:
            p_ext = p_ext.buffer(0)
        # Heal tiny sub-kerf hairline exterior slits (< min_self_gap_mm) without blunting real corners/openings
        half_gap = 0.5 * float(min_self_gap_mm)
        cl_ext = p_ext.buffer(half_gap, quad_segs=4).buffer(-half_gap, quad_segs=4)
        crack_fill = _safe_diff_mm(cl_ext, p_ext)
        tiny_cracks = [
            sl for sl in _poly_parts(crack_fill, 0.01)
            if sl.area < 3.0 and sl.buffer(-0.24, quad_segs=3).is_empty
        ]
        if tiny_cracks:
            p_ext = _safe_union_mm([p_ext, *tiny_cracks])
            if isinstance(p_ext, MultiPolygon):
                p_ext = max(_poly_parts(p_ext, 0.25), key=lambda g: g.area)
        p_ext = _prep_geom_mm(p_ext, 0.03)

        raw_holes: List[Polygon] = []
        for ring in p.interiors:
            try:
                hp = Polygon(ring)
                if not hp.is_valid:
                    hp = hp.buffer(0)
                if not hp.is_empty and hp.area >= 0.4:
                    raw_holes.append(hp)
            except Exception:
                continue

        if not raw_holes:
            rebuilt_parts.append(p_ext)
            continue

        # Sort larger holes first so clean large apertures take priority over tiny stray pinholes.
        # On multi-cell stained-glass / leadwork aperture sheets (>=5 holes), widen thin inter-cell ribs symmetrically
        # by only the exact deficit needed while clamping hole shrinkage so no >=12 mm^2 cell collapses below 55% area!
        raw_holes.sort(key=lambda h: -float(h.area))
        is_leadwork_grid = len(raw_holes) >= 5 and float(min_wall_mm) < 1.30
        eff_wall_mm = min(float(min_wall_mm), 1.18) if is_leadwork_grid else float(min_wall_mm)
        min_hole_r = 0.46 if eff_wall_mm <= 1.20 else max(0.52, 0.39 * eff_wall_mm)
        min_hole_a = 1.25 if eff_wall_mm <= 1.20 else max(1.80, 1.05 * eff_wall_mm)
        other_keepout = None
        if len(parts) > 1:
            sibs = [po.buffer(0.65, quad_segs=3) for idx_o, po in enumerate(parts) if idx_o != idx_p]
            if sibs:
                other_keepout = unary_union(sibs)
        safe_holes: List[Polygon] = []
        safe_orig_areas: List[float] = []
        safe_is_pinhole: List[bool] = []
        ext_ring = p_ext.exterior
        ext_bounds = p_ext.bounds
        for hi in raw_holes:
            orig_hi_area = float(hi.area)
            if _is_exempt_registration_pinhole_mm(hi, ext_bounds):
                safe_holes.append(hi)
                safe_orig_areas.append(orig_hi_area)
                safe_is_pinhole.append(True)
                continue
            # Never emit < 1.25 mm^2 micro-confetti interior holes (VirtualCricutVM VM_CONFETTI_SEVERE < 1.00 mm^2)
            if orig_hi_area < max(1.25, min_hole_a) or hi.buffer(-0.42, quad_segs=3).is_empty:
                continue
            is_prot_cell = bool(is_leadwork_grid and orig_hi_area >= 4.0 and not hi.buffer(-0.62, quad_segs=3).is_empty)
            d_ext = float(hi.exterior.distance(ext_ring))
            # Reinforce thin outer ribbon walls (e.g. bow loops, lantern eyelets, tracery cells) outward by <= 0.48 mm
            # before trimming inward so open decorative loop holes survive with a peel-safe outer ribbon!
            if (
                not is_leadwork_grid
                and 1.35 <= orig_hi_area <= 48.0
                and 0.25 <= d_ext < eff_wall_mm
                and not hi.buffer(-min_hole_r, quad_segs=3).is_empty
            ):
                need_wall = eff_wall_mm + 0.10
                out_grow = min(0.48, 0.82 * (need_wall - d_ext))
                grow_cand = hi.buffer(d_ext + out_grow, quad_segs=4)
                if other_keepout is not None and not other_keepout.is_empty:
                    grow_cand = _safe_diff_mm(grow_cand, other_keepout)
                if not grow_cand.is_empty:
                    cand_ext = _prep_geom_mm(_safe_union_mm([p_ext, grow_cand]), 0.03)
                    ext_parts_g = _poly_parts(cand_ext, 0.25)
                    if ext_parts_g:
                        p_ext = Polygon(max(ext_parts_g, key=lambda g: g.area).exterior)
                        ext_ring = p_ext.exterior
                        ext_bounds = p_ext.bounds
                        d_ext = float(hi.exterior.distance(ext_ring))
            d_other = min((float(hi.exterior.distance(hj.exterior)) for hj in safe_holes), default=999.0)
            d_wall = min(d_ext, d_other)
            if d_wall >= eff_wall_mm:
                safe_holes.append(hi)
                safe_orig_areas.append(orig_hi_area)
                safe_is_pinhole.append(False)
                continue
            # Tiny pinhole (< min_hole_a) or thin sliver with < eff_wall_mm wall -> seal cleanly!
            if orig_hi_area < min_hole_a or hi.buffer(-min_hole_r, quad_segs=3).is_empty:
                continue

            if is_leadwork_grid:
                cur_hi = hi
                if d_ext < eff_wall_mm:
                    ext_trim = cur_hi.difference(ext_ring.buffer(eff_wall_mm + 0.08))
                    ext_parts = _poly_parts(ext_trim, 1.5)
                    if ext_parts:
                        best_e = max(ext_parts, key=lambda g: g.area)
                        if (not is_prot_cell) or float(best_e.area) >= 0.45 * orig_hi_area:
                            cur_hi = best_e
                        elif float(best_e.area) >= 1.5 and not best_e.buffer(-0.52).is_empty:
                            cur_hi = best_e
                        else:
                            # Rim-encroaching cell cannot fit safely inside outer border -> seal it rather than notching outer rim!
                            continue
                    else:
                        continue
                # Symmetrically shave only the exact half-deficit (eff_wall_mm - d_ij)/2 from facing neighbor edges
                for idx_j in range(len(safe_holes)):
                    hj = safe_holes[idx_j]
                    d_ij = float(cur_hi.exterior.distance(hj.exterior))
                    if d_ij >= eff_wall_mm:
                        continue
                    if safe_is_pinhole[idx_j]:
                        # Never shave an exempt circular corner registration pinhole
                        trim_only_parts = _poly_parts(cur_hi.difference(hj.buffer(eff_wall_mm + 0.08)), 1.5)
                        if trim_only_parts:
                            cur_hi = max(trim_only_parts, key=lambda g: g.area)
                        continue
                    half_def = 0.5 * (eff_wall_mm - d_ij) + 0.06
                    cand_hi = cur_hi.difference(hj.buffer(d_ij + half_def))
                    cand_hj = hj.difference(cur_hi.buffer(d_ij + half_def))
                    parts_hi = _poly_parts(cand_hi, 1.5)
                    parts_hj = _poly_parts(cand_hj, 1.5)
                    hj_prot = safe_orig_areas[idx_j] >= 4.0
                    new_hj = max(parts_hj, key=lambda g: g.area) if parts_hj else None
                    new_hi = max(parts_hi, key=lambda g: g.area) if parts_hi else None
                    hj_ok = (new_hj is not None) and (not new_hj.buffer(-0.52).is_empty) and (
                        (not hj_prot) or float(new_hj.area) >= 0.55 * safe_orig_areas[idx_j]
                    )
                    hi_ok = (new_hi is not None) and (not new_hi.buffer(-0.52).is_empty) and (
                        (not is_prot_cell) or float(new_hi.area) >= 0.55 * orig_hi_area
                    )
                    if hj_ok and hi_ok:
                        safe_holes[idx_j] = new_hj
                        cur_hi = new_hi
                    elif hi_ok:
                        # Single-sided full-deficit trim when neighbor hj hit its area floor
                        full_hi_parts = _poly_parts(cur_hi.difference(hj.buffer(eff_wall_mm + 0.08)), 1.5)
                        full_hi = max(full_hi_parts, key=lambda g: g.area) if full_hi_parts else None
                        if (
                            full_hi is not None
                            and not full_hi.buffer(-0.52).is_empty
                            and ((not is_prot_cell) or float(full_hi.area) >= 0.45 * orig_hi_area)
                        ):
                            cur_hi = full_hi
                        else:
                            cur_hi = new_hi
                    elif hj_ok and float(cur_hi.exterior.distance(new_hj.exterior)) >= eff_wall_mm * 0.95:
                        safe_holes[idx_j] = new_hj
                    else:
                        # Last-chance gentle asymmetric trim (down to 45% area floor) so <1.08mm webs never trigger Pass-2 polyline blowup
                        full_hj_parts = _poly_parts(hj.difference(cur_hi.buffer(eff_wall_mm + 0.08)), 1.5)
                        full_hj = max(full_hj_parts, key=lambda g: g.area) if full_hj_parts else None
                        if (
                            full_hj is not None
                            and not full_hj.buffer(-0.52).is_empty
                            and ((not hj_prot) or float(full_hj.area) >= 0.45 * safe_orig_areas[idx_j])
                        ):
                            safe_holes[idx_j] = full_hj
                if (
                    not cur_hi.is_empty
                    and not cur_hi.buffer(-0.52).is_empty
                    and ((not is_prot_cell) or float(cur_hi.area) >= 0.45 * orig_hi_area)
                ):
                    safe_holes.append(cur_hi)
                    safe_orig_areas.append(orig_hi_area)
                    safe_is_pinhole.append(False)
                elif is_prot_cell and d_ext >= eff_wall_mm:
                    # Never swallow a >=4.0 mm^2 interior pattern/stained-glass cell completely
                    safe_holes.append(hi)
                    safe_orig_areas.append(orig_hi_area)
                    safe_is_pinhole.append(False)
                continue

            # Substantial aperture: locally trim ONLY the pinching edge with spline-margin clearance so post-cubic wall >= eff_wall_mm
            trim_wall = eff_wall_mm + (0.06 if eff_wall_mm <= 1.20 else 0.10)
            keep_out = ext_ring.buffer(trim_wall, quad_segs=4)
            if safe_holes:
                keep_out = _safe_union_mm([keep_out, *[hj.buffer(trim_wall, quad_segs=4) for hj in safe_holes]])
            trimmed = _safe_diff_mm(hi, keep_out)
            for tp in _poly_parts(trimmed, 1.2 if eff_wall_mm <= 1.20 else 1.5):
                if not tp.buffer(-min_hole_r, quad_segs=3).is_empty:
                    safe_holes.append(tp)
                    safe_orig_areas.append(float(tp.area))
                    safe_is_pinhole.append(False)

        if safe_holes:
            cur_p = _safe_diff_mm(p_ext, _safe_union_mm(safe_holes))
            for cp in _poly_parts(cur_p, 0.25):
                rebuilt_parts.append(cp)
        else:
            rebuilt_parts.append(p_ext)

    if not rebuilt_parts:
        return geom_mm
    out = unary_union(rebuilt_parts)
    return out.buffer(0) if not out.is_valid else out


def _condition_radial_spoked_motif_mm(part_p: Polygon, pinch_r: float) -> Optional[Polygon]:
    """Symmetrize and peel-harden compact Dn radial stars & snowflakes without blunting pointed tips into round lobes."""
    if not isinstance(part_p, Polygon) or part_p.is_empty or len(part_p.interiors) > 0:
        return None
    area = float(part_p.area)
    if not (14.0 <= area <= 280.0):
        return None
    bx0, by0, bx1, by1 = part_p.bounds
    bw, bh = float(bx1 - bx0), float(by1 - by0)
    if bh < 4.5 or bw < 4.5 or not (0.76 <= (bw / bh) <= 1.32):
        return None
    hull_a = float(getattr(part_p.convex_hull, "area", 0.0) or 0.0)
    sol = area / max(hull_a, 1e-6)
    if not (0.20 <= sol <= 0.72):
        return None

    cx, cy = float(part_p.centroid.x), float(part_p.centroid.y)
    # Dense polar boundary profile R(theta) around centroid
    coords = np.asarray(part_p.exterior.coords, dtype=np.float64)
    if len(coords) < 8:
        return None
    seg_d = np.linalg.norm(coords[1:] - coords[:-1], axis=1)
    dense_pts: List[np.ndarray] = []
    for si, sd in enumerate(seg_d):
        n_sub = max(1, int(math.ceil(float(sd) / 0.12)))
        ts = np.linspace(0.0, 1.0, n_sub, endpoint=False)[:, None]
        dense_pts.append(coords[si : si + 1] * (1.0 - ts) + coords[si + 1 : si + 2] * ts)
    pts_all = np.vstack(dense_pts)
    dx = pts_all[:, 0] - cx
    dy = pts_all[:, 1] - cy
    radii = np.hypot(dx, dy)
    angs = np.mod(np.arctan2(dy, dx), 2.0 * math.pi)
    n_bins = 360
    r_prof = np.zeros(n_bins, dtype=np.float64)
    bin_idx = np.clip((angs / (2.0 * math.pi) * n_bins).astype(int), 0, n_bins - 1)
    np.maximum.at(r_prof, bin_idx, radii)
    for _ in range(3):
        zero_m = r_prof <= 1e-6
        if not zero_m.any():
            break
        r_prof[zero_m] = 0.5 * (np.roll(r_prof, 1)[zero_m] + np.roll(r_prof, -1)[zero_m])
    r_smooth = gaussian_filter(r_prof, sigma=2.2, mode="wrap")
    r_max = float(r_smooth.max())
    r_min = float(r_smooth.min())
    if r_max < 3.0 or r_max < 1.28 * max(r_min, 0.2):
        return None

    def _rot_iou(deg: float) -> float:
        rp = shp_rotate(part_p, deg, origin=(cx, cy))
        u_a = float(part_p.union(rp).area)
        return float(part_p.intersection(rp).area) / max(u_a, 1e-6)

    iou_180 = _rot_iou(180.0)
    sc_6 = min(_rot_iou(60.0), iou_180)
    sc_8 = min(_rot_iou(45.0), iou_180)
    sc_4 = min(_rot_iou(90.0), iou_180)
    sc_5 = _rot_iou(72.0)

    # Count distinct radial peaks separated by >= 26 deg to disambiguate compass-8 vs 4-cross
    mid_thr = 0.50 * (r_max + r_min)
    cand_pks = [
        i for i in range(n_bins)
        if r_smooth[i] >= mid_thr and r_smooth[i] >= r_smooth[(i - 1) % n_bins] and r_smooth[i] > r_smooth[(i + 1) % n_bins]
    ]
    cand_pks.sort(key=lambda idx: float(r_smooth[idx]), reverse=True)
    peaks: List[int] = []
    for pk in cand_pks:
        if all(min(abs(pk - q), n_bins - abs(pk - q)) >= 25 for q in peaks):
            peaks.append(pk)
    n_pks_raw = len(peaks)

    if sc_6 >= 0.54 and sc_6 >= max(sc_8, sc_5) - 0.02 and n_pks_raw != 8:
        n_pks = 6
    elif sc_8 >= 0.60 or (n_pks_raw == 8 and sc_4 >= 0.62):
        n_pks = 8
    elif n_pks_raw == 6 and sc_6 >= 0.48:
        n_pks = 6
    elif n_pks_raw == 5 and sc_5 >= 0.62:
        n_pks = 5
    else:
        return None

    # Find optimal angular phase theta0 maximizing folded peak sum
    step_bins = n_bins // n_pks
    best_b0 = max(
        range(step_bins),
        key=lambda b0: sum(float(r_smooth[(b0 + m * step_bins) % n_bins]) for m in range(n_pks)),
    )
    theta0 = (float(best_b0) / float(n_bins)) * 2.0 * math.pi

    def _sample_r(theta_rad: float) -> float:
        bf = (theta_rad % (2.0 * math.pi)) / (2.0 * math.pi) * n_bins
        b_lo = int(math.floor(bf)) % n_bins
        b_hi = (b_lo + 1) % n_bins
        frac = bf - math.floor(bf)
        return float((1.0 - frac) * r_prof[b_lo] + frac * r_prof[b_hi])

    cand_sym: Optional[Polygon] = None
    if n_pks == 6:
        # Crisp 6-spoke crystal snowflake: 6 sleek parallel crystal shafts around a compact hub (never filled by side-twig valleys!)
        r_tip = float(np.percentile([_sample_r(theta0 + m * (math.pi / 3.0)) for m in range(6)], 75))
        r_tip = max(r_tip, 4.4)
        half_w = max(0.57, float(pinch_r) - 0.01)
        shoulder_r = max(half_w * 1.9, r_tip - 1.30 * half_w)
        hub_r = half_w / math.sin(math.pi / 6.0) + 0.05
        arm_polys: List[Polygon] = [Point(cx, cy).buffer(hub_r, quad_segs=6)]
        for m in range(6):
            ang = theta0 + m * (math.pi / 3.0)
            ca, sa = math.cos(ang), math.sin(ang)
            na, nb = -sa, ca
            pts_arm = [
                (cx + na * half_w, cy + nb * half_w),
                (cx + ca * shoulder_r + na * half_w, cy + sa * shoulder_r + nb * half_w),
                (cx + ca * r_tip, cy + sa * r_tip),
                (cx + ca * shoulder_r - na * half_w, cy + sa * shoulder_r - nb * half_w),
                (cx - na * half_w, cy - nb * half_w),
            ]
            arm_polys.append(Polygon(pts_arm))
            if r_tip >= 6.8:
                br_r = 0.56 * r_tip
                br_len = min(1.85, 0.27 * r_tip)
                br_hw = max(0.55, float(pinch_r) - 0.02)
                for sgn in (-1.0, 1.0):
                    bang = ang + sgn * (math.pi / 3.1)
                    cba, sba = math.cos(bang), math.sin(bang)
                    bx_c, by_c = cx + ca * br_r, cy + sa * br_r
                    b_seg = LineString([(bx_c, by_c), (bx_c + cba * br_len, by_c + sba * br_len)]).buffer(
                        br_hw, cap_style=1, join_style=1, quad_segs=3
                    )
                    arm_polys.append(b_seg)
        u6 = unary_union(arm_polys)
        u6_sol = float(u6.area) / max(float(u6.convex_hull.area), 1e-6)
        if u6_sol > 0.60 and len(arm_polys) > 7:
            u6 = unary_union(arm_polys[:7])
        cand_sym = _prep_geom_mm(u6, 0.025)
    else:
        # Crisp 5-point or 8-point (D8 equal or D4 compass) tapered starburst with deep valleys & sharp filleted tips
        sector = 2.0 * math.pi / float(n_pks)
        if n_pks == 8:
            r_card = float(np.percentile([_sample_r(theta0 + m * (math.pi / 2.0)) for m in range(4)], 75))
            r_diag = float(np.percentile([_sample_r(theta0 + (m + 0.5) * (math.pi / 2.0)) for m in range(4)], 75))
            if abs(r_card - r_diag) <= 0.14 * max(r_card, r_diag, 1e-6):
                r_card = r_diag = 0.5 * (r_card + r_diag)
            tip_rs = [max(4.4, r_card) if (m % 2 == 0) else max(4.2, r_diag) for m in range(8)]
        else:
            r_t5 = max(4.4, float(np.percentile([_sample_r(theta0 + m * sector) for m in range(n_pks)], 75)))
            tip_rs = [r_t5] * n_pks
        r_val_raw = float(np.median([_sample_r(theta0 + (m + 0.5) * sector) for m in range(n_pks)]))
        min_tip_r = max(4.2, min(tip_rs))
        r_val = max(
            min(r_val_raw, 0.43 * min_tip_r),
            0.35 * min_tip_r,
            (1.02 * float(pinch_r)) / math.sin(math.pi / float(n_pks)),
        )
        r_val = min(r_val, 0.52 * min_tip_r)
        verts: List[Tuple[float, float]] = []
        for m in range(n_pks):
            a_tip = theta0 + m * sector
            rt = max(r_val * 1.32, tip_rs[m])
            verts.append((cx + rt * math.cos(a_tip), cy + rt * math.sin(a_tip)))
            a_val = theta0 + (m + 0.5) * sector
            verts.append((cx + r_val * math.cos(a_val), cy + r_val * math.sin(a_val)))
        raw_star = Polygon(verts)
        # Micro-fillet tips (0.16 mm) & valleys (0.14 mm) for smooth drag-blade kinematics while keeping razor-sharp star points
        fil_star = raw_star.buffer(-0.16, join_style=1, quad_segs=3).buffer(0.16, join_style=1, quad_segs=3)
        if not fil_star.is_empty:
            fil_star = fil_star.buffer(0.14, join_style=1, quad_segs=3).buffer(-0.14, join_style=1, quad_segs=3)
            cand_sym = _prep_geom_mm(fil_star, 0.02)

    if isinstance(cand_sym, Polygon) and not cand_sym.is_empty and float(cand_sym.area) >= 12.5:
        iou_orig = float(cand_sym.intersection(part_p).area) / max(float(cand_sym.union(part_p).area), 1e-6)
        if iou_orig >= 0.72 and len(_poly_parts(cand_sym.buffer(-(float(pinch_r) - 0.02), quad_segs=3), 0.18)) == 1:
            return cand_sym

    # High-fidelity Dn dihedral consensus folding of part_p itself (preserves dendritic snowflake side-branches & IoU >= 0.72!)
    fold_order = 4 if (n_pks == 8 and sc_8 < 0.60) else n_pks
    rot_copies = [shp_rotate(part_p, (360.0 * k) / float(fold_order), origin=(cx, cy)) for k in range(fold_order)]
    ax_deg = math.degrees(theta0)
    refl_copies: List[Any] = []
    for rc in rot_copies:
        r0 = shp_rotate(rc, -ax_deg, origin=(cx, cy))
        r_flip = shp_scale(r0, xfact=1.0, yfact=-1.0, origin=(cx, cy))
        refl_copies.append(shp_rotate(r_flip, ax_deg, origin=(cx, cy)))
    all_copies = rot_copies + refl_copies
    pad_f = 1.6
    fx0, fy0, fx1, fy1 = bx0 - pad_f, by0 - pad_f, bx1 + pad_f, by1 + pad_f
    f_ppm = 24.0
    fw = max(24, int(round((fx1 - fx0) * f_ppm)))
    fh = max(24, int(round((fy1 - fy0) * f_ppm)))
    acc = np.zeros((fh, fw), dtype=np.float32)
    sx_f = float(fw) / max(fx1 - fx0, 1e-6)
    sy_f = float(fh) / max(fy1 - fy0, 1e-6)
    for cp_g in all_copies:
        layer_u8 = np.zeros((fh, fw), dtype=np.uint8)
        for gp_c in ([cp_g] if isinstance(cp_g, Polygon) else [g for g in getattr(cp_g, "geoms", ()) if isinstance(g, Polygon)]):
            pts_c = np.rint((np.asarray(gp_c.exterior.coords, dtype=np.float64) - np.array([fx0, fy0])) * np.array([sx_f, sy_f])).astype(np.int32)
            if len(pts_c) >= 3:
                cv2.fillPoly(layer_u8, [pts_c], 1)
        acc += layer_u8.astype(np.float32)
    cons_m = (acc >= (0.45 * float(len(all_copies))))
    if cons_m.any():
        cons_rings = _sdf_subpixel_rings_mm(cons_m, target_ppm=f_ppm, smooth_sigma_mm=0.07)
        half_f = 0.5 / f_ppm
        cons_polys = [
            Polygon([(x + half_f + fx0, y + half_f + fy0) for x, y in ext_c])
            for ext_c, _ in cons_rings
            if len(ext_c) >= 4
        ]
        cons_polys = [gp.buffer(0) if not gp.is_valid else gp for gp in cons_polys]
        cons_polys = [gp for gp in cons_polys if isinstance(gp, Polygon) and not gp.is_empty and float(gp.area) >= 8.0]
        if cons_polys:
            folded_p = max(cons_polys, key=lambda g: float(g.area))
            for grow_r in (0.0, 0.08, 0.15, 0.22):
                cand_f = _prep_geom_mm(folded_p.buffer(grow_r, join_style=2, mitre_limit=2.2) if grow_r > 0.0 else folded_p, 0.025)
                if not isinstance(cand_f, Polygon) or cand_f.is_empty:
                    continue
                if len(_poly_parts(cand_f.buffer(-(float(pinch_r) - 0.02), quad_segs=3), 0.18)) == 1:
                    iou_f = float(cand_f.intersection(part_p).area) / max(float(cand_f.union(part_p).area), 1e-6)
                    if iou_f >= 0.70:
                        return cand_f
    return None


def _condition_peel_necks_mm(
    geom: Any,
    min_neck_mm: float,
    min_island_mm2: float,
    allow_applique_islands: bool,
    *,
    prune_small_dangling_mm2: float = 0.0,
    crisp_hero_geom_mm: Optional[Any] = None,
) -> Any:
    """Condition sub-threshold peel slivers while preserving crisp architectural corners, clean windows, crisp heroes, and >=1.05mm spars."""
    if float(min_neck_mm) <= 1e-6:
        out = geom.simplify(0.03, preserve_topology=True)
        return out.buffer(0) if not out.is_valid else out

    geom = _prep_geom_mm(geom, 0.045)
    orig_parts = _poly_parts(geom, min_island_mm2)
    clean_windows = _extract_clean_window_holes_mm(geom, min_area_mm2=8.0, min_width_mm=2.2)

    # Crisp hero fast-path: skip destructive global .buffer(-r).buffer(+r) rounding inside crisp hero contours
    # (preserves crisp circular arcs, pointed snowflake arms, candle flames, bows) and ONLY thicken genuinely thin
    # < min_neck_mm necks/hanging cords that would physically fracture on mat peel!
    has_crisp_zone = (
        float(min_neck_mm) < 1.34
        and crisp_hero_geom_mm is not None
        and not getattr(crisp_hero_geom_mm, "is_empty", True)
        and geom.intersects(crisp_hero_geom_mm)
    )
    if has_crisp_zone:
        crisp_part = geom.intersection(crisp_hero_geom_mm)
        if not crisp_part.is_valid:
            crisp_part = crisp_part.buffer(0)
        non_crisp_part = _safe_diff_mm(geom, crisp_hero_geom_mm)
        if not non_crisp_part.is_valid:
            non_crisp_part = non_crisp_part.buffer(0)
        if not non_crisp_part.is_empty:
            non_crisp_cond = _condition_peel_necks_mm(
                non_crisp_part,
                min_neck_mm=min_neck_mm,
                min_island_mm2=min_island_mm2,
                allow_applique_islands=allow_applique_islands,
                prune_small_dangling_mm2=prune_small_dangling_mm2,
                crisp_hero_geom_mm=None,
            )
            combined = _safe_union_mm([crisp_part, non_crisp_cond])
        else:
            combined = crisp_part
        combined = _prep_geom_mm(combined, 0.03)
        # Locally widen ONLY genuine < min_neck_mm fracture necks and slender protruding tines within each connected piece
        # (without global .buffer(-r).buffer(+r) outer rounding or falling through to 5-ppm raster dilation!).
        pinch_r = max(0.57, 0.5 * float(min_neck_mm) + 0.04)
        win_union = _safe_union_mm(clean_windows) if clean_windows else None
        comb_parts = _poly_parts(combined, min_island_mm2)
        if comb_parts:
            healed_comb: List[Any] = []
            for part_p in comb_parts:
                if allow_applique_islands:
                    rad_sym = _condition_radial_spoked_motif_mm(part_p, pinch_r)
                    if rad_sym is not None:
                        healed_comb.append(rad_sym)
                        continue
                op_pinch = part_p.buffer(-pinch_r, quad_segs=4).buffer(pinch_r, quad_segs=4)
                if op_pinch.is_empty:
                    # Entire piece is a slender ribbon/tine (< 2*pinch_r wide): gently thicken by <= 0.22 mm
                    part_p = _prep_geom_mm(part_p.buffer(min(0.22, max(0.14, pinch_r - 0.36)), quad_segs=4), 0.03)
                    healed_comb.append(part_p)
                    continue
                lobes = _poly_parts(op_pinch, 0.25)
                neck_pool = _safe_diff_mm(part_p, op_pinch)
                pool_segs = _poly_parts(neck_pool, 0.04)
                bridge_segs = [
                    seg for seg in pool_segs
                    if len(lobes) > 1 and sum(1 for lb in lobes if seg.buffer(0.12, quad_segs=3).intersects(lb)) >= 2
                ]
                cand_p = part_p
                if bridge_segs:
                    for step_i in range(1, 6):
                        r_step = 0.12 * step_i
                        widened = _safe_union_mm([seg.buffer(r_step, quad_segs=4) for seg in bridge_segs])
                        if win_union is not None and not win_union.is_empty:
                            widened_safe = _safe_diff_mm(widened, win_union)
                            if not widened_safe.is_empty:
                                widened = widened_safe
                        cand_p = _safe_union_mm([part_p, widened])
                        if len(_poly_parts(cand_p.buffer(-(pinch_r - 0.02), quad_segs=3), 0.25)) <= 1:
                            break
                # Handle terminal slender arms/tines vs sub-kerf needle burrs in neck_pool:
                # - Intentional slender arms/tines (area >= 0.85 mm^2, e.g. 8-point antler tines or star rays) get a sleek
                #   local +0.18 mm radial reinforcement so they survive peel with razor-crisp ~1.3-1.5 mm width!
                # - Sub-0.85 mm^2 needle burrs (< 0.56 mm wide) are shaved cleanly so Check 10 never flags false fractures!
                bridge_ids = {id(s) for s in bridge_segs}
                tine_adds: List[Any] = []
                burr_trims: List[Any] = []
                for seg in pool_segs:
                    if id(seg) in bridge_ids:
                        continue
                    if float(seg.area) >= 1.10 and not seg.buffer(-0.28, quad_segs=3).is_empty:
                        t_rad = max(0.24, pinch_r - 0.30) if seg.buffer(-0.40, quad_segs=3).is_empty else min(0.20, max(0.14, pinch_r - 0.37))
                        t_grow = seg.buffer(t_rad, quad_segs=4)
                        if win_union is not None and not win_union.is_empty:
                            t_safe = _safe_diff_mm(t_grow, win_union)
                            if not t_safe.is_empty:
                                t_grow = t_safe
                        tine_adds.append(t_grow)
                    elif seg.buffer(-0.36, quad_segs=3).is_empty:
                        # Keep compact <=95 deg corner apices sitting on >= 1.25 mm base; trim narrow < 0.72 mm dangling burrs
                        contact = seg.buffer(0.09, quad_segs=2).intersection(op_pinch.boundary)
                        if contact is None or contact.is_empty or float(contact.length) < 1.25:
                            burr_trims.append(seg)
                if burr_trims:
                    trimmed_c = _safe_diff_mm(cand_p, _safe_union_mm(burr_trims))
                    if not trimmed_c.is_empty:
                        cand_p = _safe_union_mm([trimmed_c, op_pinch])
                if tine_adds:
                    cand_p = _safe_union_mm([cand_p, *tine_adds])
                healed_comb.append(_prep_geom_mm(cand_p, 0.03))
            combined = _safe_union_mm(healed_comb)
        out = _prep_geom_mm(combined, 0.03)
        return out.buffer(0) if not out.is_valid else out

    half_neck = 0.5 * float(min_neck_mm)
    opened = geom.buffer(-half_neck, quad_segs=4).buffer(half_neck, quad_segs=4)
    if opened.is_empty:
        return geom

    # Preserve crisp convex architectural/frame corners, pointed pine/botanical tips (>=38 deg on >=1.2mm base),
    # and sleek >= 1.05 mm protruding masts/spars instead of rounding every corner by half_neck.
    diff_slivers = _safe_diff_mm(geom, opened)
    kept_features: List[Polygon] = []
    corner_reach = max(0.35, 1.35 * half_neck)
    sharp_tip_reach = max(corner_reach, 2.15 * half_neck)
    opened_corner_buf = opened.buffer(corner_reach, quad_segs=3)
    opened_tip_buf = opened.buffer(sharp_tip_reach, quad_segs=3)
    for sl in _poly_parts(diff_slivers, 0.02):
        if not sl.buffer(0.08, quad_segs=2).intersects(opened):
            continue
        # Compact corner caps (e.g. 90 deg corner triangles stick out ~0.41*r past opening) stay completely crisp!
        if _safe_diff_mm(sl, opened_corner_buf).is_empty:
            kept_features.append(sl)
            continue
        # Sharp convex outer apices (e.g. 38-51 deg pine or botanical tips) protrude up to ~2.1*r past opening
        # with crescent-cap inradius r*(1-sin(a))/(1+sin(a)) >= 0.39*r while seating on a single broad base on opened.
        min_tip_er_mm = 0.69 if float(min_neck_mm) >= 1.34 else max(0.18, 0.36 * half_neck)
        if sl.area <= 18.0 and _safe_diff_mm(sl, opened_tip_buf).is_empty:
            contact = sl.buffer(0.10, quad_segs=2).intersection(opened.boundary)
            if (
                contact is not None
                and not contact.is_empty
                and float(contact.length) >= max(1.25, float(min_neck_mm) + 0.10)
                and not sl.buffer(-min_tip_er_mm, quad_segs=3).is_empty
            ):
                kept_features.append(sl)

    safe_open_half = half_neck if float(min_neck_mm) >= 1.34 else min(half_neck, 0.525)
    if half_neck > safe_open_half + 1e-6:
        opened_safe = geom.buffer(-safe_open_half, quad_segs=4).buffer(safe_open_half, quad_segs=4)
        if not opened_safe.is_empty:
            lost_spars = _safe_diff_mm(opened_safe, opened)
            for sp in _poly_parts(lost_spars, 3.0):
                if sp.buffer(0.12, quad_segs=2).intersects(opened):
                    kept_features.append(sp)

    if kept_features:
        opened = _prep_geom_mm(_safe_union_mm([opened, *kept_features]), 0.035)

    # Re-preserve clean intentional interior cutouts (>= 8 mm^2, >= 2.2 mm wide) without morphological corner blunting
    if clean_windows:
        for wh in clean_windows:
            if not opened.intersects(wh):
                continue
            cand_w = opened.difference(wh)
            if cand_w.is_empty:
                continue
            if len(_poly_parts(cand_w, min_island_mm2)) <= max(1, len(_poly_parts(opened, min_island_mm2))):
                opened = cand_w

    op_parts = _poly_parts(opened, min_island_mm2)
    if (not allow_applique_islands) and len(orig_parts) == 1 and len(op_parts) > 1:
        # Locally widen ONLY bridging neck segments whose width is genuinely < target (honoring 1.35mm glitter & 1.15mm contour floors!),
        # never dilating sleek >= target masts/spars or fusing parallel rigging lines.
        target_half = max(0.54, half_neck + 0.03)
        op_t = geom.buffer(-target_half, quad_segs=4).buffer(target_half, quad_segs=4)
        lobes = _poly_parts(op_t, min_island_mm2)
        if len(lobes) > 1:
            if float(prune_small_dangling_mm2) > 0.0:
                main_lb = max(lobes, key=lambda g: g.area)
                small_lbs = [lb for lb in lobes if lb is not main_lb and float(lb.area) < float(prune_small_dangling_mm2)]
                if small_lbs and len(small_lbs) == (len(lobes) - 1):
                    # Prune tiny non-anchored dangling fragments instead of widening stubby bridge tabs
                    keep_g = _safe_union_mm([main_lb, *kept_features]) if kept_features else main_lb
                    keep_parts = _poly_parts(keep_g, min_island_mm2)
                    if keep_parts:
                        out = _prep_geom_mm(max(keep_parts, key=lambda g: g.area), 0.04)
                        return out.buffer(0) if not out.is_valid else out
            neck_pool = _safe_diff_mm(geom, op_t)
            bridge_segs = [
                seg for seg in _poly_parts(neck_pool, 0.05)
                if sum(1 for lb in lobes if seg.buffer(0.12, quad_segs=3).intersects(lb)) >= 2
            ]
            if bridge_segs:
                cand = geom
                win_union = _safe_union_mm(clean_windows) if clean_windows else None
                for step_i in range(1, 7):
                    r_step = 0.14 * step_i
                    widened = _safe_union_mm([seg.buffer(r_step, quad_segs=4) for seg in bridge_segs])
                    if win_union is not None and not win_union.is_empty:
                        widened_safe = _safe_diff_mm(widened, win_union)
                        if not widened_safe.is_empty:
                            widened = widened_safe
                    cand = _safe_union_mm([geom, widened])
                    er_check = cand.buffer(-(target_half - 0.01), quad_segs=3)
                    if len(_poly_parts(er_check, 0.5)) == 1:
                        break
                out = _prep_geom_mm(cand, 0.04)
                return out.buffer(0) if not out.is_valid else out
        # Preserve 1-piece continuity (downstream peel hardener widens any residual thin neck cleanly).
        out = _prep_geom_mm(geom, 0.04)
        return out.buffer(0) if not out.is_valid else out

    out = _prep_geom_mm(opened, 0.04)
    return out.buffer(0) if not out.is_valid else out


def _find_1cc_pinch_lobes_10ppm(mask_u8: np.ndarray, min_neck_mm: float = 1.10, ppm: float = 10.0) -> Tuple[int, Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray]]:
    """Detect if a 1-CC 10-ppm sheet suffers a sub-min_neck_mm peel fracture or eroded hourglass pinch."""
    n_fg = int(cv2.connectedComponents(mask_u8, connectivity=8)[0] - 1)
    if n_fg != 1:
        return 0, None, None, None
    r_op = 0.50 * float(min_neck_mm) * float(ppm)
    r_fine = 0.375 * float(min_neck_mm) * float(ppm)
    min_pinch_seed = max(2, int(round(0.015 * float(ppm) * float(ppm))))
    min_fine_lobe = max(4, int(round(0.18 * float(ppm) * float(ppm))))
    dist = cv2.distanceTransform(np.pad(mask_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    er_open = (dist >= (r_op + 0.5)).astype(np.uint8)
    if cv2.countNonZero(er_open) == 0:
        return 0, None, None, None
    n_eo = int(cv2.connectedComponents(er_open, connectivity=8)[0] - 1)
    if n_eo <= 1:
        er_f = (dist >= (r_fine + 0.5)).astype(np.uint8)
        n_ef, cc_ef, st_ef, _ = cv2.connectedComponentsWithStats(er_f, connectivity=8)
        sig_ef = [el for el in range(1, n_ef) if int(st_ef[el, cv2.CC_STAT_AREA]) >= min_fine_lobe]
        if len(sig_ef) > 1:
            lbl_map = np.zeros_like(cc_ef)
            for ni, el in enumerate(sig_ef, start=1):
                lbl_map[cc_ef == el] = ni
            return len(sig_ef), lbl_map, er_f, dist
        return 0, None, None, None
    d_op = cv2.distanceTransform((er_open == 0).astype(np.uint8), cv2.DIST_L2, 5)
    opened = ((d_op <= r_op) & (mask_u8 > 0)).astype(np.uint8)
    n_op, cc_op, st_op, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
    if n_op > 2:
        return n_op - 1, cc_op, opened, dist
    er_pinch = (dist >= r_op).astype(np.uint8)
    n_ep, cc_ep = cv2.connectedComponents(er_pinch, connectivity=8)
    if n_ep > 2:
        eo_vals = cc_ep[er_open > 0]
        if eo_vals.size > 0:
            cnts = np.bincount(eo_vals, minlength=n_ep)
            sig_ep = [el for el in range(1, n_ep) if int(cnts[el]) >= min_pinch_seed]
            if len(sig_ep) > 1:
                lbl_map = np.zeros_like(cc_ep)
                for ni, el in enumerate(sig_ep, start=1):
                    lbl_map[cc_ep == el] = ni
                return len(sig_ep), lbl_map, opened, dist
    return 0, None, None, None


def _verify_and_heal_cubic_sheet_mm(
    geom_mm: Any,
    d_pt: str,
    w_mm: float,
    h_mm: float,
    *,
    enforce_single_cc: bool = False,
    max_err_pt: float = 0.45,
    corner_deg: float = 55.0,
    window_mm: float = 1.05,
) -> Tuple[Any, str]:
    """Verify fitted cubic SVG rings have 0 Pass-2 ring tears, 0 spatial pinches, and 0 1-CC peel pinches; surgically heal if needed."""
    if not d_pt or not d_pt.strip():
        return geom_mm, d_pt
    canvas = Polygon([(0.0, 0.0), (float(w_mm), 0.0), (float(w_mm), float(h_mm)), (0.0, float(h_mm))])
    ppm = 10.0
    k3 = np.ones((3, 3), dtype=np.uint8)
    k4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    k5_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k7_ell = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))

    cur_geom = geom_mm
    cur_d = d_pt
    for _outer in range(3):
        subs = _sample_subpaths_mm(cur_d, mat=IDENTITY_MAT)
        rings = [pts for pts, cl in subs if cl and len(pts) >= 3]
        if not rings:
            break
        sp_hits, iw_hits = _audit_rings_spatial_pinches(
            rings, self_pinch_mm=0.38, min_arc_sep_mm=2.0, inter_web_mm=0.40
        )
        has_tears = _check_sheet_ring_tears(rings, min_neck_mm=1.12, ppm=ppm, min_void_mm2=1.2)

        xs = [float(np.min(r[:, 0])) for r in rings] + [float(np.max(r[:, 0])) for r in rings]
        ys = [float(np.min(r[:, 1])) for r in rings] + [float(np.max(r[:, 1])) for r in rings]
        pad_mm = 1.2
        x0_mm = math.floor(min(xs) - pad_mm)
        y0_mm = math.floor(min(ys) - pad_mm)
        W = max(8, int(math.ceil((max(xs) + pad_mm - x0_mm) * ppm)) + 2)
        H = max(8, int(math.ceil((max(ys) + pad_mm - y0_mm) * ppm)) + 2)

        if not (sp_hits or iw_hits or has_tears or enforce_single_cc):
            break
        cur_m = _rasterize_rings_xor(rings, x0_mm, y0_mm, W, H, ppm)
        n_fg_orig = int(cv2.connectedComponents(cur_m, connectivity=8)[0] - 1)
        if n_fg_orig == 0:
            break

        def _count_holes_and_max_sol_jump(test_arr: np.ndarray, ref_arr: np.ndarray) -> Tuple[int, int, float]:
            nh_t = int(cv2.connectedComponents(np.pad((test_arr == 0).astype(np.uint8), 1, mode="constant", constant_values=1), connectivity=4)[0] - 2)
            nh_r = int(cv2.connectedComponents(np.pad((ref_arr == 0).astype(np.uint8), 1, mode="constant", constant_values=1), connectivity=4)[0] - 2)
            cnt_t, _ = cv2.findContours(test_arr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt_r, _ = cv2.findContours(ref_arr.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            sol_jump = 0.0
            if cnt_t and cnt_r and n_fg_orig >= 1:
                # Only compute full hull jump when single component or small local sheet
                if n_fg_orig == 1:
                    ht = float(cv2.contourArea(cv2.convexHull(np.vstack(cnt_t))))
                    hr = float(cv2.contourArea(cv2.convexHull(np.vstack(cnt_r))))
                    st_ = float(cv2.countNonZero(test_arr)) / max(1.0, ht)
                    sr_ = float(cv2.countNonZero(ref_arr)) / max(1.0, hr)
                    if sr_ <= 0.68:
                        sol_jump = st_ - sr_
            return nh_t, nh_r, sol_jump
        # Protect exempt circular corner registration pinholes (~2.0 mm dia) from web widening or sealing
        pinhole_protect_mask = np.zeros((H, W), dtype=bool)
        ys_fg, xs_fg = np.nonzero(cur_m)
        if len(ys_fg) > 0:
            bx0_m, bx1_m = int(xs_fg.min()), int(xs_fg.max())
            by0_m, by1_m = int(ys_fg.min()), int(ys_fg.max())
            inv_pin = np.pad((cur_m == 0).astype(np.uint8), 1, mode="constant", constant_values=1)
            nh_p, lbh_p, sth_p, cth_p = cv2.connectedComponentsWithStats(inv_pin, connectivity=4)
            ext_p = int(lbh_p[0, 0])
            p2_10 = ppm * ppm
            for lbi in range(1, nh_p):
                if lbi == ext_p:
                    continue
                ha_mm2 = float(sth_p[lbi, cv2.CC_STAT_AREA]) / p2_10
                if not (_PINHOLE_MIN_AREA_MM2 <= ha_mm2 <= 6.5):
                    continue
                bw_mm = float(sth_p[lbi, cv2.CC_STAT_WIDTH]) / ppm
                bh_mm = float(sth_p[lbi, cv2.CC_STAT_HEIGHT]) / ppm
                if min(bw_mm, bh_mm) < _PINHOLE_MIN_DIAM_MM or max(bw_mm, bh_mm) > 3.2:
                    continue
                cx_p = float(cth_p[lbi][0]) - 1.0
                cy_p = float(cth_p[lbi][1]) - 1.0
                dc_mm = min(
                    math.hypot(cx_p - kx, cy_p - ky) / ppm
                    for kx, ky in ((bx0_m, by0_m), (bx1_m, by0_m), (bx0_m, by1_m), (bx1_m, by1_m))
                )
                if dc_mm > 14.0:
                    continue
                sub_p = (lbh_p[1:-1, 1:-1] == lbi)
                cnts_p, _ = cv2.findContours(sub_p.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts_p:
                    per_p = float(cv2.arcLength(cnts_p[0], True))
                    if per_p > 1e-3:
                        circ_p = (4.0 * math.pi * float(sth_p[lbi, cv2.CC_STAT_AREA])) / (per_p * per_p)
                        if circ_p >= 0.65:
                            pinhole_protect_mask |= sub_p
        n_pinch_lobes, pinch_lbls, pinch_op, _pinch_dist = (
            _find_1cc_pinch_lobes_10ppm(cur_m, min_neck_mm=1.12, ppm=ppm)
            if (enforce_single_cc and n_fg_orig == 1)
            else (0, None, None, None)
        )
        if not sp_hits and not iw_hits and not has_tears and n_pinch_lobes <= 1:
            break

        # Fast inner raster convergence loop: converge ALL ring-pinch webs to >=1.28mm and 1-CC necks to >=1.20mm
        # on the 10-ppm raster BEFORE refitting cubics (leaves comfortable margin for SDF + cubic tolerance).
        any_changed = False
        target_web_mm = 1.28 + 0.08 * _outer
        target_neck_mm = 1.20 + 0.06 * _outer
        r_w = 0.50 * target_web_mm * ppm
        thresh_px = target_web_mm * ppm + 2.0
        max_seal_px = int(round(1.6 * ppm * ppm))

        # Step A: Heal spatial pinches (sp_hits + iw_hits) once on cur_m
        for _d_val, mx, my in (list(sp_hits) + list(iw_hits)):
            px = int(round((float(mx) - x0_mm) * ppm))
            py = int(round((float(my) - y0_mm) * ppm))
            if not (0 <= px < W and 0 <= py < H):
                continue
            r_roi = int(round(1.4 * ppm))
            ry0, ry1 = max(0, py - r_roi), min(H, py + r_roi + 1)
            rx0, rx1 = max(0, px - r_roi), min(W, px + r_roi + 1)
            yy, xx = np.ogrid[ry0:ry1, rx0:rx1]
            roi_l = ((xx - px) ** 2 + (yy - py) ** 2) <= (r_roi * r_roi)
            sub_c = cur_m[ry0:ry1, rx0:rx1]
            closed_s = cv2.morphologyEx(sub_c, cv2.MORPH_CLOSE, k5_ell)
            add_l = (closed_s > 0) & (sub_c == 0) & roi_l & (~pinhole_protect_mask[ry0:ry1, rx0:rx1])
            if add_l.any():
                test_m = cur_m.copy()
                test_m[ry0:ry1, rx0:rx1][add_l] = 1
                if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                    # Never bridge an exterior concave V-valley (e.g. snowflake/leaf arms) into a new artificial hole!
                    sub_ref = cur_m[ry0:ry1, rx0:rx1]
                    sub_tst = test_m[ry0:ry1, rx0:rx1]
                    nh_after, nh_before, _ = _count_holes_and_max_sol_jump(sub_tst, sub_ref)
                    if nh_after <= nh_before:
                        cur_m = test_m
                        any_changed = True

        # Step B: Converge all ring-pinch webs & 1-CC neck pinches in up to 6 fast raster passes (<15 ms each)
        for _inner in range(6):
            step_changed = False
            dist_m = cv2.distanceTransform(
                np.pad(cur_m, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            er_w = (dist_m >= (r_w + 0.5)).astype(np.uint8)
            d_w = cv2.distanceTransform((er_w == 0).astype(np.uint8), cv2.DIST_L2, 5) if cv2.countNonZero(er_w) > 0 else None
            op_w = ((d_w <= r_w) & (cur_m > 0)).astype(np.uint8) if d_w is not None else np.zeros_like(cur_m)
            tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_local_void_merges(
                cur_m, op_w, ppm, min_void_mm2=1.2, pad=6
            )
            probe_w = op_w
            if tears == 0:
                er_p = (dist_m >= r_w).astype(np.uint8)
                if cv2.countNonZero(er_p) > 0:
                    tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_local_void_merges(
                        cur_m, er_p, ppm, min_void_mm2=1.2, pad=6
                    )
                    probe_w = er_p

            if tears > 0 and merges and cc_b is not None and cc_a is not None:
                cb_c = cc_b[6:-6, 6:-6]
                ca_c = cc_a[6:-6, 6:-6]
                torn_all = (cur_m > 0) & (probe_w == 0)
                for la, lbs in merges:
                    torn_la = torn_all & (ca_c == la)
                    if not torn_la.any() or len(lbs) < 2:
                        continue
                    ys_t, xs_t = np.nonzero(torn_la)
                    pad_l = int(math.ceil(1.5 * ppm)) + 4
                    ry0, ry1 = max(0, int(ys_t.min()) - pad_l), min(H, int(ys_t.max()) + pad_l + 1)
                    rx0, rx1 = max(0, int(xs_t.min()) - pad_l), min(W, int(xs_t.max()) + pad_l + 1)
                    sub_cb = cb_c[ry0:ry1, rx0:rx1]
                    sub_torn = torn_la[ry0:ry1, rx0:rx1]
                    torn_halo = cv2.dilate(sub_torn.astype(np.uint8), k7_ell) > 0
                    near_set = set(np.unique(sub_cb[torn_halo]).tolist())
                    present = [lb for lb in lbs if lb in near_set]
                    if len(present) < 2:
                        present = [lb for lb in lbs if bool((sub_cb == lb).any())]
                    if len(present) < 2 or not sub_torn.any():
                        continue
                    if len(present) <= 20:
                        min1 = np.full(sub_cb.shape, np.inf, dtype=np.float32)
                        min2 = np.full(sub_cb.shape, np.inf, dtype=np.float32)
                        for lb in present:
                            dlb = cv2.distanceTransform((sub_cb != lb).astype(np.uint8), cv2.DIST_L2, 5)
                            lt1 = dlb < min1
                            min2 = np.where(lt1, min1, np.minimum(min2, dlb))
                            min1 = np.where(lt1, dlb, min1)
                        wsum = min1 + min2
                        loc_web = sub_torn & (wsum <= thresh_px)
                        if not loc_web.any():
                            mw = float(wsum[sub_torn].min())
                            if math.isfinite(mw):
                                loc_web = sub_torn & (wsum <= (mw + 2.0))
                    else:
                        loc_web = sub_torn & (dist_m[ry0:ry1, rx0:rx1] <= (0.58 * target_web_mm * ppm))
                        if not loc_web.any():
                            loc_web = sub_torn
                    if not loc_web.any():
                        continue
                    non_ext = sorted((lb for lb in present if lb != ext_lbl), key=lambda lb: int(st_b[lb, cv2.CC_STAT_AREA]))
                    non_ext_mask = np.isin(sub_cb, non_ext) if non_ext else (sub_cb == ext_lbl)
                    # Widen torn web by 1-2px into adjacent voids (2px when web is very thin, 1px when close to target)
                    k_wid = k5_ell if _inner < 2 else k3
                    dil = (cv2.dilate(loc_web.astype(np.uint8), k_wid) > 0) & (cur_m[ry0:ry1, rx0:rx1] == 0) & non_ext_mask & (~pinhole_protect_mask[ry0:ry1, rx0:rx1])
                    if not dil.any():
                        dil = (cv2.dilate(loc_web.astype(np.uint8), k3) > 0) & (cur_m[ry0:ry1, rx0:rx1] == 0) & (~pinhole_protect_mask[ry0:ry1, rx0:rx1])
                    if dil.any():
                        test_m = cur_m.copy()
                        test_m[ry0:ry1, rx0:rx1][dil] = 1
                        if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                            nh_a, nh_b, _ = _count_holes_and_max_sol_jump(test_m[ry0:ry1, rx0:rx1], cur_m[ry0:ry1, rx0:rx1])
                            if nh_a <= nh_b:
                                cur_m = test_m
                                step_changed = True
                                any_changed = True
                                continue
                    if non_ext and int(st_b[non_ext[0], cv2.CC_STAT_AREA]) <= max_seal_px:
                        v_fill = cb_c == non_ext[0]
                        if not bool((v_fill & pinhole_protect_mask).any()):
                            test_m = cur_m.copy()
                            test_m[v_fill] = 1
                            if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == n_fg_orig:
                                cur_m = test_m
                                step_changed = True
                                any_changed = True

            # Check and reinforce any 1-CC neck pinch in the same inner raster pass
            if enforce_single_cc and n_fg_orig == 1:
                n_pl_in, pl_in, po_in, _ = _find_1cc_pinch_lobes_10ppm(cur_m, min_neck_mm=target_neck_mm, ppm=ppm)
                if n_pl_in > 1 and pl_in is not None and po_in is not None:
                    necks = ((cur_m > 0) & (po_in == 0)).astype(np.uint8)
                    n_nk, cc_nk, st_nk, _ = cv2.connectedComponentsWithStats(necks, connectivity=8)
                    bridge_px = np.zeros_like(cur_m)
                    for nl in range(1, n_nk):
                        nx0 = max(0, int(st_nk[nl, cv2.CC_STAT_LEFT]) - 1)
                        ny0 = max(0, int(st_nk[nl, cv2.CC_STAT_TOP]) - 1)
                        nx1 = min(W, int(st_nk[nl, cv2.CC_STAT_LEFT] + st_nk[nl, cv2.CC_STAT_WIDTH]) + 1)
                        ny1 = min(H, int(st_nk[nl, cv2.CC_STAT_TOP] + st_nk[nl, cv2.CC_STAT_HEIGHT]) + 1)
                        sub_nm = (cc_nk[ny0:ny1, nx0:nx1] == nl).astype(np.uint8)
                        touch = cv2.dilate(sub_nm, k3) > 0
                        if len(set(np.unique(pl_in[ny0:ny1, nx0:nx1][touch]).tolist()) - {0}) >= 2:
                            bridge_px[ny0:ny1, nx0:nx1] |= sub_nm
                    if bridge_px.any():
                        add_br = (cv2.dilate(bridge_px, k5_ell) > 0) & (cur_m == 0) & (~pinhole_protect_mask)
                        if add_br.any():
                            cur_m[add_br] = 1
                            step_changed = True
                            any_changed = True
                    else:
                        areas_l = [int(np.count_nonzero(pl_in == li)) for li in range(1, n_pl_in + 1)]
                        main_l = 1 + int(np.argmax(areas_l))
                        main_pts = np.argwhere(pl_in == main_l)
                        mp = main_pts[:: max(1, len(main_pts) // 250)]
                        thick_br = max(13, int(round((target_neck_mm + 0.14) * ppm)))
                        for li in range(1, n_pl_in + 1):
                            if li == main_l:
                                continue
                            sub_pts = np.argwhere(pl_in == li)
                            if len(sub_pts) == 0 or len(mp) == 0:
                                continue
                            sp_s = sub_pts[:: max(1, len(sub_pts) // 120)]
                            d2 = (sp_s[:, None, 0] - mp[None, :, 0]) ** 2 + (sp_s[:, None, 1] - mp[None, :, 1]) ** 2
                            si, mi = np.unravel_index(int(np.argmin(d2)), d2.shape)
                            cv2.line(
                                cur_m,
                                (int(sp_s[si, 1]), int(sp_s[si, 0])),
                                (int(mp[mi, 1]), int(mp[mi, 0])),
                                1,
                                thickness=thick_br,
                            )
                            step_changed = True
                            any_changed = True

            if not step_changed:
                break

        if not any_changed:
            break

        if pinhole_protect_mask.any():
            cur_m[pinhole_protect_mask] = 0
        healed_rings = _sdf_subpixel_rings_mm(cur_m > 0, target_ppm=ppm, smooth_sigma_mm=0.11)
        half_px_mm = 0.5 / ppm
        healed_polys: List[Polygon] = []
        for ext, holes in healed_rings:
            try:
                ext_s = [(x + half_px_mm + x0_mm, y + half_px_mm + y0_mm) for x, y in ext]
                holes_s = [[(x + half_px_mm + x0_mm, y + half_px_mm + y0_mm) for x, y in hr] for hr in holes]
                p = Polygon(ext_s, holes_s)
                if not p.is_valid:
                    p = p.buffer(0)
                if not p.is_empty and p.area >= 0.4:
                    healed_polys.append(p)
            except Exception:
                continue
        if not healed_polys:
            break
        cand_geom = unary_union(healed_polys).intersection(canvas)
        if not cand_geom.is_valid:
            cand_geom = cand_geom.buffer(0)
        if cand_geom.is_empty:
            break
        cand_d, _ = shapely_geom_to_cubic_d_pt(
            cand_geom, max_err_pt=float(max_err_pt), corner_deg=corner_deg, window_mm=window_mm
        )
        if not cand_d:
            break
        cur_geom, cur_d = cand_geom, cand_d
    return cur_geom, cur_d


def condition_organic_silhouette_16ppm(
    mask_bool: np.ndarray,
    w_mm: float,
    h_mm: float,
    src_ppm: float = 5.0,
    target_ppm: float = 16.0,
    min_neck_mm: float = 1.45,
    min_island_mm2: float = 6.0,
    frame_clip_geom_mm: Optional[Any] = None,
    anchor_to_bottom_or_frame: bool = True,
    allow_applique_islands: bool = False,
    fill_hex: str = "#1B432C",
    name: str = "Organic_Hero",
    crisp_hero_mask: Optional[np.ndarray] = None,
    rings_mm_override: Optional[Sequence[Dict[str, Any]]] = None,
    texture_op: Optional[str] = None,
    paper_finish: Optional[str] = None,
    max_holes: int = 48,
    region_mask: Optional[np.ndarray] = None,
    phase_offset: float = 0.0,
) -> Dict[str, Any]:
    """Upsample organic mask to 16 ppm SDF, condition in Shapely mm-space, fit cubic Beziers, and rasterize at src_ppm."""
    w, h = float(w_mm), float(h_mm)
    if rings_mm_override:
        return build_plane_from_rings_mm(
            name=name,
            rings_mm=rings_mm_override,
            fill_hex=fill_hex,
            w_mm=w,
            h_mm=h,
            ppm=src_ppm,
            bonding="FLAT_GLUE" if allow_applique_islands else "FOAM_TAPE",
            frame_clip_geom_mm=frame_clip_geom_mm,
        )
    m = np.asarray(mask_bool, dtype=bool)
    eff_ppm = max(16.0, float(target_ppm))
    hi_w = max(8, int(round(w * eff_ppm)))
    hi_h = max(8, int(round(h * eff_ppm)))

    if not np.any(m):
        empty = Polygon()
        return build_plane_artifact(name, empty, fill_hex, w, h, ppm=src_ppm, d_pt="")
    orig_n_cc = int(cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1)

    # Exact 4-corner analytical rectangle fast path for solid full-bleed base sheets (zero corner rounding!)
    if bool(np.all(m)) and (frame_clip_geom_mm is None or frame_clip_geom_mm.is_empty):
        canvas_rect = Polygon([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
        d_rect = _cmds_mm_to_d_pt([_rect_cmds_mm(0.0, 0.0, w, h, ccw=False)])
        return build_plane_artifact(
            name=name,
            geom_mm=canvas_rect,
            fill_hex=fill_hex,
            w_mm=w,
            h_mm=h,
            ppm=src_ppm,
            d_pt=d_rect,
            bonding="FLAT_GLUE" if allow_applique_islands else "FOAM_TAPE",
        )

    has_crisp_hero = False
    crisp_hero_geom_mm: Optional[Any] = None
    if crisp_hero_mask is not None:
        ch_arr = np.asarray(crisp_hero_mask) > 0
        if ch_arr.ndim == 2 and ch_arr.any():
            if ch_arr.shape != m.shape:
                ch_arr = cv2.resize(ch_arr.astype(np.uint8), (m.shape[1], m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
            if np.any(ch_arr & m):
                has_crisp_hero = True
                # Build crisp hero spatial envelope in mm coordinates from connected boxes of ch_arr
                ch_h, ch_w = ch_arr.shape[:2]
                sx_mm = w / float(max(ch_w, 1))
                sy_mm = h / float(max(ch_h, 1))
                n_ch, _, st_ch, _ = cv2.connectedComponentsWithStats(ch_arr.astype(np.uint8), connectivity=8)
                ch_boxes: List[Polygon] = []
                for ci in range(1, n_ch):
                    x0 = max(0.0, float(st_ch[ci, cv2.CC_STAT_LEFT]) * sx_mm - 0.5)
                    y0 = max(0.0, float(st_ch[ci, cv2.CC_STAT_TOP]) * sy_mm - 0.5)
                    x1 = min(w, float(st_ch[ci, cv2.CC_STAT_LEFT] + st_ch[ci, cv2.CC_STAT_WIDTH]) * sx_mm + 0.5)
                    y1 = min(h, float(st_ch[ci, cv2.CC_STAT_TOP] + st_ch[ci, cv2.CC_STAT_HEIGHT]) * sy_mm + 0.5)
                    if x1 > x0 and y1 > y0:
                        ch_boxes.append(Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
                if ch_boxes:
                    crisp_hero_geom_mm = unary_union(ch_boxes)

    # Smooth upsample to >= 16 ppm before Gaussian SDF zero-isocontour extraction (tighter 0.10mm sigma on crisp heroes & appliques)
    is_crisp_detail = bool(has_crisp_hero or allow_applique_islands)
    m_hi = cv2.resize(m.astype(np.float32), (hi_w, hi_h), interpolation=cv2.INTER_CUBIC) >= 0.5
    sdf_sigma_mm = 0.10 if is_crisp_detail else 0.20
    rings = _sdf_subpixel_rings_mm(m_hi, target_ppm=eff_ppm, smooth_sigma_mm=sdf_sigma_mm)

    polys: List[Polygon] = []
    for ext, holes in rings:
        try:
            p = Polygon(ext, holes)
            if not p.is_valid:
                p = p.buffer(0)
            p = _prep_geom_mm(p, 0.045)
            if not p.is_empty and p.area >= 0.5:
                for gp in _poly_parts(p, 0.5):
                    polys.append(gp)
        except Exception:
            continue

    if not polys:
        empty = Polygon()
        return build_plane_artifact(name, empty, fill_hex, w, h, ppm=src_ppm, d_pt="")

    geom = _prep_geom_mm(_safe_union_mm(polys), 0.05)
    canvas = Polygon([(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)])
    geom = geom.intersection(canvas)

    geom = _condition_peel_necks_mm(
        geom,
        min_neck_mm=float(min_neck_mm),
        min_island_mm2=float(min_island_mm2),
        allow_applique_islands=bool(allow_applique_islands),
        prune_small_dangling_mm2=(70.0 if (anchor_to_bottom_or_frame and not allow_applique_islands) else 0.0),
        crisp_hero_geom_mm=crisp_hero_geom_mm,
    )
    geom = geom.intersection(canvas)

    if frame_clip_geom_mm is not None and not frame_clip_geom_mm.is_empty:
        geom = geom.intersection(frame_clip_geom_mm)

    # Filter or anchor islands (ZERO straight sky-crossing cv2.line rods!)
    if isinstance(geom, Polygon):
        parts = [geom]
    elif hasattr(geom, "geoms"):
        parts = [g for g in geom.geoms if isinstance(g, Polygon)]
    else:
        parts = []
    eff_min_isl = max(12.5, float(min_island_mm2)) if allow_applique_islands else float(min_island_mm2)
    is_glit_app = str(paper_finish or "").strip().lower() == "glitter" or float(min_neck_mm) >= 1.34
    app_pinch_r = 0.74 if is_glit_app else 0.56
    kept: List[Polygon] = []
    for p in parts:
        if p.is_empty or p.area < 0.5:
            continue
        if allow_applique_islands:
            p_hull_a = float(getattr(p.convex_hull, "area", 0.0) or 0.0)
            p_sol = float(p.area) / max(p_hull_a, 1e-6)
            is_spoked_motif = (not is_glit_app) and p_sol <= 0.72 and float(p.area) >= 18.0
            inscr_r_req = max(0.60, app_pinch_r + 0.04) if is_spoked_motif else (1.02 if is_glit_app else 0.96)
            er_ap = _poly_parts(p.buffer(-app_pinch_r, quad_segs=3), 0.18)
            if len(er_ap) > 1:
                # First try local bridge reinforcement for compact motifs (stars/snowflakes/rosettes <= 160 mm^2); else split cleanly at pinch!
                healed_ap: Optional[Polygon] = None
                if float(p.area) <= 160.0:
                    op_ap = p.buffer(-app_pinch_r, quad_segs=4).buffer(app_pinch_r, quad_segs=4)
                    op_lobes_ap = _poly_parts(op_ap, 0.18)
                    br_ap = [
                        sg for sg in _poly_parts(_safe_diff_mm(p, op_ap), 0.02)
                        if sum(1 for lb in op_lobes_ap if sg.buffer(0.12, quad_segs=2).intersects(lb)) >= 2
                    ]
                    if br_ap:
                        for st_ap in (0.16, 0.28, 0.40):
                            c_ap = _prep_geom_mm(_safe_union_mm([p, *[sg.buffer(st_ap, quad_segs=4) for sg in br_ap]]), 0.03)
                            if isinstance(c_ap, Polygon) and len(_poly_parts(c_ap.buffer(-(app_pinch_r - 0.02), quad_segs=3), 0.18)) <= 1:
                                healed_ap = c_ap
                                break
                if healed_ap is not None and float(healed_ap.area) >= eff_min_isl and not healed_ap.buffer(-inscr_r_req, quad_segs=4).is_empty:
                    kept.append(healed_ap)
                    continue
                for lb_ap in er_ap:
                    if float(lb_ap.area) < 0.20:
                        continue
                    re_ap = _prep_geom_mm(lb_ap.buffer(app_pinch_r, quad_segs=4).intersection(p.buffer(0.05, quad_segs=2)), 0.03)
                    for sub_p in _poly_parts(re_ap, eff_min_isl):
                        if not sub_p.buffer(-0.96, quad_segs=4).is_empty and len(_poly_parts(sub_p.buffer(-(app_pinch_r - 0.02), quad_segs=3), 0.18)) <= 1:
                            kept.append(sub_p)
                continue
            if p.area >= eff_min_isl and not p.buffer(-inscr_r_req, quad_segs=4).is_empty and len(er_ap) <= 1:
                kept.append(p)
        elif p.area >= eff_min_isl:
            kept.append(p)
    if allow_applique_islands and len(kept) > 12:
        kept = sorted(kept, key=lambda g: float(g.area), reverse=True)[:12]
    if not kept and parts:
        kept = [max(parts, key=lambda g: g.area)]

    if kept and anchor_to_bottom_or_frame and not allow_applique_islands:
        # Keep single primary component anchored to canvas boundary/bottom
        minx, miny, maxx, maxy = canvas.bounds
        anchored = [
            p for p in kept
            if (p.bounds[0] <= minx + 0.8 or p.bounds[2] >= maxx - 0.8 or p.bounds[1] <= miny + 0.8 or p.bounds[3] >= maxy - 0.8)
        ]
        if anchored:
            kept = [max(anchored, key=lambda g: g.area)]
        else:
            # Ground primary hero to bottom rabbet with a subtle full-width base plinth (no sky-crossing rods)
            main_p = max(kept, key=lambda g: g.area)
            plinth_h = min(4.0, 0.04 * h)
            plinth = Polygon([(0.0, h - plinth_h), (w, h - plinth_h), (w, h), (0.0, h)])
            kept = [main_p, plinth]

    geom_final = unary_union(kept) if kept else Polygon()
    req_wall_floor = max(1.12, float(min_neck_mm) + 0.06)
    target_wall_mm = req_wall_floor if is_crisp_detail else max(1.36, req_wall_floor)
    geom_final = _heal_subkerf_and_ring_hazards_mm(
        geom_final, min_wall_mm=target_wall_mm, min_self_gap_mm=0.44
    )
    if texture_op and not allow_applique_islands and not geom_final.is_empty:
        lat_res = synthesize_contour_lattice_overlay(
            texture_op,
            geom_final,
            region_mask=region_mask,
            w_mm=w,
            h_mm=h,
            paper_finish=paper_finish or "matte",
            max_holes=int(max_holes),
            phase_offset=float(phase_offset),
        )
        lat_geom = lat_res.get("geom_mm")
        if (
            lat_geom is not None
            and not getattr(lat_geom, "is_empty", True)
            and abs(float(lat_geom.area) - float(geom_final.area)) >= 2.0
        ):
            lat_healed = _heal_subkerf_and_ring_hazards_mm(
                lat_geom, min_wall_mm=target_wall_mm, min_self_gap_mm=0.44
            )
            if not getattr(lat_healed, "is_empty", True):
                geom_final = lat_healed
    if frame_clip_geom_mm is not None and not frame_clip_geom_mm.is_empty:
        geom_final = geom_final.intersection(frame_clip_geom_mm)
    geom_final = _prep_geom_mm(geom_final.intersection(canvas), 0.03)
    fit_err_pt = 0.26 if is_crisp_detail else 0.42
    fit_corner_deg = 42.0 if is_crisp_detail else 55.0
    fit_win_mm = 0.78 if is_crisp_detail else 1.05
    d_pt, _ = shapely_geom_to_cubic_d_pt(geom_final, max_err_pt=fit_err_pt, corner_deg=fit_corner_deg, window_mm=fit_win_mm)
    geom_final, d_pt = _verify_and_heal_cubic_sheet_mm(
        geom_final,
        d_pt,
        w_mm=w,
        h_mm=h,
        enforce_single_cc=(orig_n_cc == 1),
        max_err_pt=fit_err_pt,
        corner_deg=fit_corner_deg,
        window_mm=fit_win_mm,
    )
    return build_plane_artifact(
        name=name,
        geom_mm=geom_final,
        fill_hex=fill_hex,
        w_mm=w,
        h_mm=h,
        ppm=src_ppm,
        d_pt=d_pt,
        bonding="FLAT_GLUE" if allow_applique_islands else "FOAM_TAPE",
    )


def punch_registration_pinholes_in_plane(
    plane: Dict[str, Any],
    pin_centers_mm: Sequence[Tuple[float, float]],
    w_mm: float,
    h_mm: float,
    hole_d_mm: float = 1.8,
    ppm: float = 5.0,
) -> Dict[str, Any]:
    """Punch analytical opposite-winding circular registration pinholes into a hybrid plane's geom_mm, d_pt, and mask simultaneously."""
    out = dict(plane)
    if not pin_centers_mm:
        return out
    geom = out.get("geom_mm")
    if geom is None or getattr(geom, "is_empty", True):
        return out

    r_mm = max(0.35, 0.5 * float(hole_d_mm))
    w, h = float(w_mm), float(h_mm)
    new_geom = geom
    appended_hole_cmds: List[List[Tuple[str, Tuple[float, ...]]]] = []
    recompute_d_pt = False

    for cx_mm, cy_mm in pin_centers_mm:
        cx, cy = float(cx_mm), float(cy_mm)
        hole_poly = Point(cx, cy).buffer(r_mm, resolution=32)
        if not new_geom.intersects(hole_poly):
            continue
        # Only punch if the sheet has solid margin around the pinhole (or at least covers the center)
        if not new_geom.buffer(-0.25).contains(hole_poly):
            # Skip partial-edge pinholes that would notch a thin rim or miss the sheet
            continue
        cand_geom = new_geom.difference(hole_poly)
        if cand_geom.is_empty:
            continue
        new_geom = cand_geom
        appended_hole_cmds.append(_ellipse_cmds_mm(cx, cy, r_mm, r_mm, ccw=True))

    if not appended_hole_cmds:
        return out

    existing_d = str(out.get("d_pt") or "").strip()
    if existing_d and not recompute_d_pt:
        holes_d = _cmds_mm_to_d_pt(appended_hole_cmds)
        # Prepend registration pinholes BEFORE existing paths so holes ALWAYS cut before outer sheet perimeters
        new_d = f"{holes_d} {existing_d}".strip()
    else:
        new_d, _ = shapely_geom_to_cubic_d_pt(new_geom)

    out["geom_mm"] = new_geom
    out["rings_mm"] = _geom_to_rings_mm(new_geom)
    out["d_pt"] = new_d
    out["mask"] = rasterize_svg_d_to_mask(new_d, w, h, ppm=ppm)
    return out


def punch_registration_pinholes_in_planes(
    planes: Sequence[Dict[str, Any]],
    pin_centers_mm: Sequence[Tuple[float, float]],
    w_mm: float,
    h_mm: float,
    hole_d_mm: float = 1.8,
    ppm: float = 5.0,
) -> List[Dict[str, Any]]:
    """Punch analytical registration pinholes across all eligible planes in a hybrid stack."""
    return [
        punch_registration_pinholes_in_plane(
            pl, pin_centers_mm, w_mm=w_mm, h_mm=h_mm, hole_d_mm=hole_d_mm, ppm=ppm
        )
        for pl in planes
    ]


# ---------------------------------------------------------------------------
# Multi-Layer Backed-Window Punch & Single-Backplate Die-Cut Ornament Eyelet
# ---------------------------------------------------------------------------

def _hex_to_lab_vec(hex_str: str) -> np.ndarray:
    """Convert '#RRGGBB' string to a float32 CIELAB 3-vector (OpenCV float32 scale: L in [0,100], a/b in [-127,127])."""
    h = str(hex_str or "#808080").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        r, g, b = 128, 128, 128
    else:
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    arr = np.array([[[r, g, b]]], dtype=np.float32) / 255.0
    return cv2.cvtColor(arr, cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)


def _fit_cover_rgb_u8(rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Center cover-crop and resize RGB uint8 image cleanly to (target_h, target_w) matching semantic_plane_realizer."""
    arr = np.asarray(rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[2] == 4:
        arr = arr[:, :, :3]
    arr = arr.astype(np.uint8)
    sh, sw = arr.shape[:2]
    if sw == target_w and sh == target_h:
        return arr
    target_ar = float(target_w) / max(float(target_h), 1.0)
    src_ar = float(sw) / max(float(sh), 1.0)
    if src_ar > target_ar + 1e-4:
        nw = max(1, int(round(sh * target_ar)))
        x0 = max(0, (sw - nw) // 2)
        cropped = arr[:, x0 : x0 + nw]
    elif src_ar < target_ar - 1e-4:
        nh = max(1, int(round(sw / target_ar)))
        y0 = max(0, (sh - nh) // 2)
        cropped = arr[y0 : y0 + nh, :]
    else:
        cropped = arr
    interp = cv2.INTER_AREA if (cropped.shape[1] >= target_w and cropped.shape[0] >= target_h) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)


def _local_punch_is_peel_safe(
    mask_bool: np.ndarray,
    punch_bool: np.ndarray,
    ppm: float,
    *,
    min_wall_mm: float = 1.25,
) -> bool:
    """Verify punching punch_bool from mask_bool preserves component count and >= min_wall_mm peel-safe walls."""
    ys, xs = np.nonzero(punch_bool)
    if len(ys) == 0:
        return False
    H, W = mask_bool.shape
    pad = int(math.ceil(max(2.5, float(min_wall_mm) * 2.0) * float(ppm))) + 8
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(H, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(W, int(xs.max()) + pad + 1)

    before_c = mask_bool[y0:y1, x0:x1].astype(np.uint8)
    after_c = (mask_bool[y0:y1, x0:x1] & (~punch_bool[y0:y1, x0:x1])).astype(np.uint8)
    if not after_c.any():
        return False
    n_fg_b = int(cv2.connectedComponents(before_c, connectivity=8)[0] - 1)
    n_fg_a = int(cv2.connectedComponents(after_c, connectivity=8)[0] - 1)
    if n_fg_a > n_fg_b:
        return False

    r_w = 0.50 * float(min_wall_mm) * float(ppm)
    er_thr = max(1.5, r_w - (0.15 if ppm <= 6.0 else 0.0)) if ppm < 10.0 else (r_w + 0.5)

    def _op_stats(m_u8: np.ndarray) -> Tuple[int, int]:
        dist = cv2.distanceTransform(np.pad(m_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        er = (dist >= er_thr).astype(np.uint8)
        if not er.any():
            return 0, 0
        d_back = cv2.distanceTransform((er == 0).astype(np.uint8), cv2.DIST_L2, 5)
        op = ((d_back <= r_w) & (m_u8 > 0)).astype(np.uint8)
        n_op = int(cv2.connectedComponents(op, connectivity=8)[0] - 1)
        # Count background void merges under exact-EDT opening (ring-pinch tear check)
        min_v_px = max(4, int(round(1.5 * float(ppm) * float(ppm))))
        pb = np.pad(m_u8, 6, mode="constant", constant_values=0)
        n_vb, cc_b, st_b, _ = cv2.connectedComponentsWithStats((pb == 0).astype(np.uint8), connectivity=4)
        ext = int(cc_b[0, 0])
        sig = [ext] + [lb for lb in range(1, n_vb) if lb != ext and int(st_b[lb, cv2.CC_STAT_AREA]) >= min_v_px]
        if len(sig) <= 1:
            return n_op, 0
        pa = np.pad(op, 6, mode="constant", constant_values=0)
        _, cc_a = cv2.connectedComponents((pa == 0).astype(np.uint8), connectivity=4)
        b2a = np.zeros(n_vb, dtype=np.int32)
        b2a[cc_b.ravel()] = cc_a.ravel()
        grps: Dict[int, int] = {}
        for lb in sig:
            la = int(b2a[lb])
            grps[la] = grps.get(la, 0) + 1
        tears = sum(cnt - 1 for cnt in grps.values() if cnt >= 2)
        return n_op, tears

    n_op_b, tears_b = _op_stats(before_c)
    n_op_a, tears_a = _op_stats(after_c)
    return (n_op_a <= max(1, n_op_b)) and (tears_a <= tears_b)


def punch_backed_windows_multi_layer(
    masks: Sequence[np.ndarray],
    colors: Sequence[str],
    adapted_rgb: Optional[np.ndarray],
    adaptation_plan: Optional[Dict[str, Any]],
    ppm: float,
    *,
    pad_px: int = 0,
    bondings: Optional[Sequence[str]] = None,
    multipiece_indices: Optional[Sequence[int]] = None,
    min_window_area_mm2: float = 8.0,
    min_window_width_mm: float = 2.1,
    min_wall_mm: float = 1.28,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Punch luminous/backed_window & true-aperture openings cleanly through ALL opaque layers above reveals_z_idx."""
    out = [(m > 0).copy() for m in masks]
    has_true_ap = bool(true_aperture_bboxes_px) or (
        isinstance(true_aperture_mask, np.ndarray) and bool(true_aperture_mask.any())
    )
    if len(out) < 3 or (adapted_rgb is None and not has_true_ap) or float(ppm) <= 0.0:
        return out, []
    H, W = out[0].shape[:2]
    pad = max(0, int(pad_px))
    in_h, in_w = H - 2 * pad, W - 2 * pad
    if in_h < 16 or in_w < 16:
        return out, []

    pal_lab = np.stack([_hex_to_lab_vec(c) for c in colors], axis=0)
    mp_set = {int(i) for i in (multipiece_indices or ())}
    # Determine glow / backed_window candidate sheets at z <= 1
    z_planes = list((adaptation_plan or {}).get("z_planes") or [])
    bw_hexes = {
        "#" + str(p.get("swatch_hex") or "").lstrip("#").upper()
        for p in z_planes
        if str(p.get("anchor_mode") or "").strip().lower() == "backed_window"
    }
    glow_indices: List[int] = []
    for g in range(min(2, len(out) - 1)):
        hx = "#" + str(colors[g]).lstrip("#").upper()
        is_explicit_bw = (hx in bw_hexes) or (
            g < len(z_planes) and str(z_planes[g].get("anchor_mode") or "").strip().lower() == "backed_window"
        )
        r_g = int(hx[1:3], 16) if len(hx) == 7 else 128
        g_g = int(hx[3:5], 16) if len(hx) == 7 else 128
        b_g = int(hx[5:7], 16) if len(hx) == 7 else 128
        is_luminous_base = (g == 0) and (
            float(pal_lab[0, 0]) >= 65.0 or (r_g >= 200 and g_g >= 135 and b_g <= 185 and float(pal_lab[0, 0]) >= 58.0)
        )
        if is_explicit_bw or is_luminous_base:
            glow_indices.append(g)
    if not glow_indices and not has_true_ap:
        return out, []

    full_lab: Optional[np.ndarray] = None
    if adapted_rgb is not None:
        in_rgb = _fit_cover_rgb_u8(adapted_rgb, in_w, in_h)
        in_lab = cv2.cvtColor(in_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        full_lab = np.zeros((H, W, 3), dtype=np.float32)
        full_lab[pad : pad + in_h, pad : pad + in_w] = in_lab
    in_roi = np.zeros((H, W), dtype=bool)
    in_roi[pad : pad + in_h, pad : pad + in_w] = True

    p2 = float(ppm) * float(ppm)
    min_area_px = max(8, int(round(float(min_window_area_mm2) * p2)))
    k3 = np.ones((3, 3), dtype=np.uint8)
    r_col15 = max(2, int(round(1.5 * float(ppm))))
    k_col15 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_col15 + 1, 2 * r_col15 + 1))
    r_col08 = max(2, int(round(0.8 * float(ppm))))
    k_col08 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_col08 + 1, 2 * r_col08 + 1))
    punched_log: List[Dict[str, Any]] = []

    for g in glow_indices:
        if full_lab is None:
            break
        glow_sheet = out[g]
        if not glow_sheet.any():
            continue
        d_glow = np.linalg.norm(full_lab - pal_lab[g][None, None, :], axis=2)

        # Compute min Lab distance among covering opaque layers strictly above g
        d_upper_min = np.full((H, W), 999.0, dtype=np.float32)
        any_covered = np.zeros((H, W), dtype=bool)
        for j in range(g + 1, len(out)):
            if j in mp_set:
                continue
            mj = out[j]
            if not mj.any():
                continue
            any_covered |= mj
            dj = np.linalg.norm(full_lab - pal_lab[j][None, None, :], axis=2)
            d_upper_min = np.where(mj, np.minimum(d_upper_min, dj), d_upper_min)

        covered_glow = in_roi & glow_sheet & any_covered & (d_glow <= 24.0) & ((d_glow + 4.0) < d_upper_min)
        if int(covered_glow.sum()) < min_area_px:
            continue

        n_cc, cc, st, _ = cv2.connectedComponentsWithStats(covered_glow.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            area_px = int(st[cid, cv2.CC_STAT_AREA])
            if area_px < min_area_px:
                continue
            x0 = int(st[cid, cv2.CC_STAT_LEFT])
            y0 = int(st[cid, cv2.CC_STAT_TOP])
            cw = int(st[cid, cv2.CC_STAT_WIDTH])
            ch = int(st[cid, cv2.CC_STAT_HEIGHT])
            sub_w = (cc[y0 : y0 + ch, x0 : x0 + cw] == cid).astype(np.uint8)
            dt_w = cv2.distanceTransform(np.pad(sub_w, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            max_w_mm = 2.0 * float(dt_w.max()) / float(ppm)
            if max_w_mm < float(min_window_width_mm):
                continue

            win_full = np.zeros((H, W), dtype=bool)
            win_full[y0 : y0 + ch, x0 : x0 + cw] = sub_w > 0

            # Guard against unhosted orphan windows (e.g. dormer wall dropped off L_host, leaving only bare snow/sky):
            # identify the intended surrounding architectural wall/hero layer L_host from adapted_rgb's immediate border
            # ring and require W's dilated 1.5 mm border collar to be enclosed >= 72% by solid cardstock on out[L_host].
            pad_c = r_col15 + 2
            cy0, cy1 = max(0, y0 - pad_c), min(H, y0 + ch + pad_c)
            cx0, cx1 = max(0, x0 - pad_c), min(W, x0 + cw + pad_c)
            win_crop = win_full[cy0:cy1, cx0:cx1].astype(np.uint8)
            roi_crop = in_roi[cy0:cy1, cx0:cx1]
            col15_crop = (cv2.dilate(win_crop, k_col15) > 0) & (win_crop == 0) & roi_crop
            col08_crop = (cv2.dilate(win_crop, k_col08) > 0) & (win_crop == 0) & roi_crop
            col15_px = int(col15_crop.sum())
            if col15_px >= 8 and len(out) > g + 1:
                probe_crop = col08_crop if int(col08_crop.sum()) >= 8 else col15_crop
                c_lab = full_lab[cy0:cy1, cx0:cx1][probe_crop]
                d_all = np.linalg.norm(c_lab[:, None, :] - pal_lab[None, :, :], axis=2)
                nearest_all = np.argmin(d_all, axis=1)
                non_glow = (nearest_all > g) & (d_all[np.arange(len(c_lab)), nearest_all] <= 36.0)
                if int(non_glow.sum()) >= 4:
                    ng_layers = nearest_all[non_glow]
                    counts_h = np.bincount(ng_layers, minlength=len(out))
                    l_host = int(np.argmax(counts_h))
                    host_share = float(counts_h[l_host]) / float(len(ng_layers))
                    encl_host = float((out[l_host][cy0:cy1, cx0:cx1] & col15_crop).sum()) / float(col15_px)
                    if host_share >= 0.65:
                        if encl_host < 0.72:
                            continue
                    else:
                        # Window straddles a multi-layer architectural seam in adapted_rgb: verify dominant host
                        # kept >=72% of its own adapted border AND intended host union encloses >=72% of 1.5mm collar.
                        c15_lab = full_lab[cy0:cy1, cx0:cx1][col15_crop]
                        d15 = np.linalg.norm(c15_lab[:, None, :] - pal_lab[None, :, :], axis=2)
                        n15 = np.argmin(d15, axis=1)
                        host_own_mask = (n15 == l_host)
                        if int(host_own_mask.sum()) >= 4:
                            own_ret = float(out[l_host][cy0:cy1, cx0:cx1][col15_crop][host_own_mask].mean())
                            if own_ret < 0.72:
                                continue
                        intended_hosts = [
                            hi for hi in range(g + 1, len(out))
                            if float(counts_h[hi]) / float(len(ng_layers)) >= 0.18
                        ]
                        if intended_hosts:
                            u_host = np.zeros_like(col15_crop)
                            for hi in intended_hosts:
                                u_host |= out[hi][cy0:cy1, cx0:cx1]
                            if (float((u_host & col15_crop).sum()) / float(col15_px)) < 0.72:
                                continue

            # Identify ALL opaque layers above g that cover this window region; also include any upper FLAT_GLUE
            # non-multipiece sheet resting above a punched host so window punching never creates FLAT_GLUE air overhangs!
            covering = [
                li for li in range(g + 1, len(out))
                if li not in mp_set and int((out[li] & win_full).sum()) >= max(4, int(0.15 * area_px))
            ]
            if covering and bondings is not None and len(bondings) == len(out):
                cov_set = set(covering)
                min_cov = min(covering)
                for u_li in range(min_cov + 1, len(out)):
                    if u_li in cov_set or u_li in mp_set:
                        continue
                    if str(bondings[u_li]).upper() == "FLAT_GLUE" and bool((out[u_li] & win_full).any()):
                        covering.append(u_li)
                        cov_set.add(u_li)
                covering.sort()
            if not covering:
                continue

            # Try full window first, then 1-px inset if any covering layer has a tight wall
            accepted_win: Optional[np.ndarray] = None
            for inset_iter in range(2):
                if inset_iter == 0:
                    w_cand = win_full
                else:
                    er_sub = cv2.erode(sub_w, k3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                    if int(er_sub.sum()) < int(round(max(6.5, float(min_window_area_mm2) - 1.5) * p2)):
                        break
                    dt_er = cv2.distanceTransform(np.pad(er_sub, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    if (2.0 * float(dt_er.max()) / float(ppm)) < max(1.9, float(min_window_width_mm) - 0.2):
                        break
                    w_cand = np.zeros((H, W), dtype=bool)
                    w_cand[y0 : y0 + ch, x0 : x0 + cw] = er_sub > 0

                if all(
                    _local_punch_is_peel_safe(out[li], w_cand, ppm, min_wall_mm=min_wall_mm)
                    for li in covering
                ):
                    accepted_win = w_cand
                    break

            if accepted_win is not None:
                for li in covering:
                    out[li] = out[li] & (~accepted_win)
                punched_log.append({
                    "glow_layer": int(g),
                    "punched_layers": [int(li) for li in covering],
                    "area_mm2": round(float(accepted_win.sum()) / p2, 1),
                    "width_mm": round(max_w_mm, 2),
                })

    # Also punch declared true apertures T_ap for BOTH reveals_z_idx == 0 AND reveals_z_idx > 0
    # cleanly through all covering opaque layers strictly above reveals_z_idx.
    t_ap_full_arg = (
        (true_aperture_mask > 0)
        if (isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (H, W))
        else None
    )
    ap_min_area_px = max(4, int(round(min(float(min_window_area_mm2), 4.0) * p2)))
    ap_min_width_mm = min(float(min_window_width_mm), 1.35)
    ap_tasks: List[Tuple[int, np.ndarray]] = []
    for ap_rec in (true_aperture_bboxes_px or ()):
        if not isinstance(ap_rec, dict):
            continue
        rz = max(0, int(ap_rec.get("reveals_z_idx", 0)))
        if rz >= len(out) - 1:
            continue
        bpx = ap_rec.get("bbox_px")
        if not isinstance(bpx, (list, tuple)) or len(bpx) != 4:
            continue
        if str(ap_rec.get("coord_order") or "").lower() == "xyxy":
            ax0, ay0, ax1, ay1 = [int(v) for v in bpx]
        else:
            ay0, ax0, ay1, ax1 = [int(v) for v in bpx]
        ay0, ay1 = max(0, min(H, ay0)), max(0, min(H, ay1))
        ax0, ax1 = max(0, min(W, ax0)), max(0, min(W, ax1))
        if ay1 <= ay0 or ax1 <= ax0:
            continue
        roi_ap = np.zeros((H, W), dtype=bool)
        roi_ap[ay0:ay1, ax0:ax1] = True
        roi_ap &= in_roi
        if not roi_ap.any():
            continue
        if t_ap_full_arg is not None and (roi_ap & t_ap_full_arg).any():
            ap_cand = roi_ap & t_ap_full_arg
        else:
            ap_cand = np.zeros((H, W), dtype=bool)
            for u_li in range(rz + 1, len(out)):
                if u_li in mp_set or not out[u_li].any():
                    continue
                holes_u = binary_fill_holes(out[u_li]) & (~out[u_li]) & roi_ap
                if holes_u.any():
                    ap_cand |= holes_u
            if full_lab is not None and 0 <= rz < len(pal_lab):
                d_rz = np.linalg.norm(full_lab - pal_lab[rz][None, None, :], axis=2)
                d_up_ap = np.full((H, W), 999.0, dtype=np.float32)
                for u_li in range(rz + 1, len(out)):
                    if u_li in mp_set or not out[u_li].any():
                        continue
                    dj_ap = np.linalg.norm(full_lab - pal_lab[u_li][None, None, :], axis=2)
                    d_up_ap = np.where(out[u_li], np.minimum(d_up_ap, dj_ap), d_up_ap)
                ap_cand |= (roi_ap & out[rz] & (d_rz <= 26.0) & ((d_rz + 3.0) < d_up_ap))
        if ap_cand.any():
            ap_tasks.append((rz, ap_cand))
    if (not true_aperture_bboxes_px) and t_ap_full_arg is not None and t_ap_full_arg.any():
        ap_tasks.append((0, t_ap_full_arg & in_roi))

    for rz, ap_region in ap_tasks:
        n_ap, cc_ap, st_ap, _ = cv2.connectedComponentsWithStats(ap_region.astype(np.uint8), connectivity=8)
        for cid_a in range(1, n_ap):
            area_a = int(st_ap[cid_a, cv2.CC_STAT_AREA])
            if area_a < ap_min_area_px:
                continue
            x0a = int(st_ap[cid_a, cv2.CC_STAT_LEFT])
            y0a = int(st_ap[cid_a, cv2.CC_STAT_TOP])
            cwa = int(st_ap[cid_a, cv2.CC_STAT_WIDTH])
            cha = int(st_ap[cid_a, cv2.CC_STAT_HEIGHT])
            sub_a = (cc_ap[y0a : y0a + cha, x0a : x0a + cwa] == cid_a).astype(np.uint8)
            dt_a = cv2.distanceTransform(np.pad(sub_a, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            max_wa_mm = 2.0 * float(dt_a.max()) / float(ppm)
            if max_wa_mm < ap_min_width_mm:
                continue
            win_a = np.zeros((H, W), dtype=bool)
            win_a[y0a : y0a + cha, x0a : x0a + cwa] = sub_a > 0
            cov_ap = [
                li for li in range(rz + 1, len(out))
                if li not in mp_set and int((out[li] & win_a).sum()) >= max(4, int(0.15 * area_a))
            ]
            if cov_ap and bondings is not None and len(bondings) == len(out):
                cov_set_a = set(cov_ap)
                min_cov_a = min(cov_ap)
                for u_li in range(min_cov_a + 1, len(out)):
                    if u_li in cov_set_a or u_li in mp_set:
                        continue
                    if str(bondings[u_li]).upper() == "FLAT_GLUE" and bool((out[u_li] & win_a).any()):
                        cov_ap.append(u_li)
                        cov_set_a.add(u_li)
                cov_ap.sort()
            if not cov_ap:
                continue
            accepted_a: Optional[np.ndarray] = None
            for inset_i in range(2):
                if inset_i == 0:
                    w_try = win_a
                else:
                    er_sub_a = cv2.erode(sub_a, k3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                    if int(er_sub_a.sum()) < ap_min_area_px:
                        break
                    dt_ea = cv2.distanceTransform(np.pad(er_sub_a, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    if (2.0 * float(dt_ea.max()) / float(ppm)) < max(1.15, ap_min_width_mm - 0.15):
                        break
                    w_try = np.zeros((H, W), dtype=bool)
                    w_try[y0a : y0a + cha, x0a : x0a + cwa] = er_sub_a > 0
                if all(_local_punch_is_peel_safe(out[li], w_try, ppm, min_wall_mm=min_wall_mm) for li in cov_ap):
                    accepted_a = w_try
                    break
            if accepted_a is not None:
                for li in cov_ap:
                    out[li] = out[li] & (~accepted_a)
                punched_log.append({
                    "glow_layer": int(rz),
                    "reveals_z_idx": int(rz),
                    "punched_layers": [int(li) for li in cov_ap],
                    "area_mm2": round(float(accepted_a.sum()) / p2, 1),
                    "width_mm": round(max_wa_mm, 2),
                    "is_true_aperture": True,
                })

    return out, punched_log


def _has_open_top_eyelet_hole(base_mask: np.ndarray, upper_fg: np.ndarray, ppm: float) -> bool:
    """Return True if L00 already carries an unobstructed, peel-safe circular hanging hole in its upper zone."""
    ys_b, _ = np.where(base_mask)
    if len(ys_b) == 0:
        return False
    y0_b = int(ys_b.min())
    bh_b = max(1, int(ys_b.max()) - y0_b + 1)
    top_limit_y = float(y0_b) + max(18.0 * float(ppm), 0.35 * float(bh_b))
    holes_m = binary_fill_holes(base_mask) & (~base_mask)
    if not holes_m.any():
        return False
    n_cc, cc, st, cen = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=8)
    p2 = float(ppm) * float(ppm)
    dist_base = cv2.distanceTransform(np.pad(base_mask.astype(np.uint8), 1, constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    k3 = np.ones((3, 3), dtype=np.uint8)
    for lbl in range(1, n_cc):
        area_mm2 = float(st[lbl, cv2.CC_STAT_AREA]) / max(p2, 1e-6)
        if not (5.0 <= area_mm2 <= 45.0):
            continue
        cy = float(cen[lbl, 1])
        if cy > top_limit_y:
            continue
        hm = cc == lbl
        if upper_fg.any() and bool((hm & upper_fg).any()):
            continue
        cnts, _ = cv2.findContours(hm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        perim = float(cv2.arcLength(cnts[0], True))
        if perim <= 1e-3:
            continue
        circ = (4.0 * math.pi * float(st[lbl, cv2.CC_STAT_AREA])) / (perim * perim)
        if circ < 0.65:
            continue
        rim = (cv2.dilate(hm.astype(np.uint8), k3) > 0) & base_mask
        if rim.any() and (2.0 * float(dist_base[rim].min()) / float(ppm)) >= 1.6:
            return True
    return False


def weld_single_backplate_eyelet(
    masks: Sequence[np.ndarray],
    ppm: float,
    pen_draw_paths: Optional[Sequence[Dict[str, Any]]] = None,
    allow_expand: bool = True,
    tight_crop_top: bool = True,
    return_shift: bool = False,
) -> Tuple[Any, ...]:
    """Synthesize a compact, flush, rounded hanging eyelet tab strictly on L00 (zero vertical stalk on L01+)."""
    if not masks:
        empty_pens = [dict(p) for p in (pen_draw_paths or [])]
        return ([], empty_pens, (0.0, 0.0)) if return_shift else ([], empty_pens)

    H0, W0 = masks[0].shape
    hy0, hx0 = np.where(masks[0] > 0)
    if len(hy0) == 0:
        copy_m = [(m > 0).copy() for m in masks]
        copy_p = [dict(p) for p in (pen_draw_paths or [])]
        return (copy_m, copy_p, (0.0, 0.0)) if return_shift else (copy_m, copy_p)

    ppm_f = max(float(ppm), 1e-6)
    r_out_px = 4.2 * ppm_f       # 8.4 mm outer diameter
    r_hole_px = 1.6 * ppm_f      # 3.2 mm inner diameter (8.04 mm^2 area, 2.6 mm solid wall)
    neck_half_px = 2.6 * ppm_f   # 5.2 mm compact flush collar strictly on L00
    margin_px = int(np.ceil(4.5 * ppm_f))
    shift_x = 0.0
    shift_y = 0.0

    out = [(m > 0).copy() for m in masks]
    shifted_pens: List[Dict[str, Any]] = []
    for p in (pen_draw_paths or []):
        pc = dict(p)
        if "polylines_px" in pc:
            pc["polylines_px"] = [[(float(px), float(py)) for px, py in poly] for poly in pc["polylines_px"]]
        if "polylines_mm" in pc:
            pc["polylines_mm"] = [[(float(mx), float(my)) for mx, my in poly] for poly in pc["polylines_mm"]]
        shifted_pens.append(pc)

    def _shift_all_pens(dx_px: float, dy_px: float) -> None:
        dx_mm, dy_mm = dx_px / ppm_f, dy_px / ppm_f
        for pc in shifted_pens:
            if "polylines_px" in pc:
                pc["polylines_px"] = [
                    [(px + dx_px, py + dy_px) for px, py in poly] for poly in pc["polylines_px"]
                ]
            if "polylines_mm" in pc:
                pc["polylines_mm"] = [
                    [(mx + dx_mm, my + dy_mm) for mx, my in poly] for poly in pc["polylines_mm"]
                ]

    upper_fg_0 = np.zeros((H0, W0), dtype=bool)
    for um in out[1:]:
        upper_fg_0 |= um
    if _has_open_top_eyelet_hole(out[0], upper_fg_0, ppm_f):
        return (out, shifted_pens, (0.0, 0.0)) if return_shift else (out, shifted_pens)

    if allow_expand:
        top_y0 = int(hy0.min())
        needed_top = int(round(10.5 * ppm_f))
        extra_top = max(0, needed_top - top_y0)
        if extra_top > 0:
            H_pad = H0 + extra_top
            padded = []
            for m in out:
                c = np.zeros((H_pad, W0), dtype=bool)
                c[extra_top : extra_top + H0, :] = m
                padded.append(c)
            out = padded
            shift_y += float(extra_top)
            _shift_all_pens(0.0, float(extra_top))

    H, W = out[0].shape
    base_mask = out[0]
    hy, hx = np.where(base_mask)
    y_min, y_max = int(hy.min()), int(hy.max())
    bbox_h = max(1, y_max - y_min + 1)
    upper_half_y = y_min + int(round(max(16.0 * ppm_f, 0.32 * bbox_h)))
    com_x = float(hx.mean())
    cx_com = max(0, min(W - 1, int(round(com_x))))
    probe_half = max(1, int(round(neck_half_px)))

    # Anchor strictly on L00 (base_mask): prefer center of mass when L00 reaches upper zone, else highest L00 peak
    bx0 = max(0, cx_com - probe_half)
    bx1 = min(W, cx_com + probe_half + 1)
    upper_band = base_mask[: min(H, upper_half_y + 1), bx0:bx1]
    ys_u, xs_u = np.where(upper_band)
    if len(ys_u) > 0:
        if base_mask[: min(H, upper_half_y + 1), cx_com].any():
            cx = cx_com
        else:
            cand_cols = bx0 + xs_u
            cx = int(cand_cols[int(np.argmin(np.abs(cand_cols - com_x)))])
    else:
        top_band_h = max(1, int(round(0.10 * bbox_h)))
        top_cap = np.zeros((H, W), dtype=bool)
        top_cap[: min(H, y_min + top_band_h + 1), :] = base_mask[: min(H, y_min + top_band_h + 1), :]
        n_cc, cc, _, _ = cv2.connectedComponentsWithStats(top_cap.astype(np.uint8), connectivity=8)
        best_key = None
        cx = int(hx[int(np.argmin(np.abs(hx - com_x)))])
        for lbl in range(1, n_cc):
            cy_c, cx_c = np.where(cc == lbl)
            if len(cx_c) == 0:
                continue
            min_dx = float(np.abs(cx_c - com_x).min())
            mean_x = float(cx_c.mean())
            key = (min_dx, int(cy_c.min()), abs(mean_x - com_x), mean_x)
            if best_key is None or key < best_key:
                best_key = key
                cx_mean = max(0, min(W - 1, int(round(mean_x))))
                if top_cap[:, cx_mean].any():
                    cx = cx_mean
                else:
                    cx = int(cx_c[int(np.argmin(np.abs(cx_c - mean_x)))])

    extra_left = 0
    extra_right = 0
    if allow_expand:
        extra_left = max(0, margin_px - cx)
        extra_right = max(0, (cx + margin_px) - (W - 1))
        if extra_left > 0 or extra_right > 0:
            W_pad = W + extra_left + extra_right
            padded = []
            for m in out:
                c = np.zeros((H, W_pad), dtype=bool)
                c[:, extra_left : extra_left + W] = m
                padded.append(c)
            out = padded
            shift_x += float(extra_left)
            cx += extra_left
            W = W_pad
            base_mask = out[0]
            _shift_all_pens(float(extra_left), 0.0)
    else:
        cx = max(margin_px, min(W - 1 - margin_px, cx))

    ys_l0 = np.where(base_mask[:, cx])[0]
    y0_col = int(ys_l0.min()) if len(ys_l0) > 0 else y_min

    # Compact flush seating on L00's crown (zero downward stalk into L01+)
    y_run_end = y0_col
    while y_run_end < H and base_mask[y_run_end, cx]:
        y_run_end += 1
    bar_thick = y_run_end - y0_col
    overlap_px = int(round(2.4 * ppm_f))
    if bar_thick >= int(round(1.6 * ppm_f)):
        overlap_px = min(overlap_px, max(1, bar_thick - 1))
    neck_bottom_y = min(H - 1, y0_col + overlap_px)

    cy = max(margin_px, y0_col - int(round(2.4 * ppm_f)))
    # Ensure L01+ never blocks the open hanging hole (nudge cy upward minimally ONLY if L01+ encroaches on the hole)
    upper_fg = np.zeros((H, W), dtype=bool)
    for um in out[1:]:
        upper_fg |= um
    if upper_fg.any():
        r_clear_px = (1.6 + 0.45) * ppm_f
        r_clear_i = int(np.ceil(r_clear_px))
        y_clear_floor = max(margin_px, min(y_min, int(np.where(upper_fg)[0].min())) - int(round(2.4 * ppm_f)))
        while cy > y_clear_floor:
            y_lo = max(0, cy - r_clear_i)
            y_hi = min(H, cy + r_clear_i + 1)
            x_lo = max(0, cx - r_clear_i)
            x_hi = min(W, cx + r_clear_i + 1)
            sub = upper_fg[y_lo:y_hi, x_lo:x_hi]
            if not sub.any():
                break
            sy_sub, sx_sub = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            if not (((sx_sub - cx) ** 2 + (sy_sub - cy) ** 2 <= r_clear_px ** 2) & sub).any():
                break
            cy -= 1

    if allow_expand and cy < margin_px:
        add_top = margin_px - cy
        H_pad = H + add_top
        padded = []
        for m in out:
            c = np.zeros((H_pad, W), dtype=bool)
            c[add_top : add_top + H, :] = m
            padded.append(c)
        out = padded
        shift_y += float(add_top)
        cy += add_top
        neck_bottom_y += add_top
        H = H_pad
        base_mask = out[0]
        _shift_all_pens(0.0, float(add_top))

    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot(xx - cx, yy - cy)
    neck = (np.abs(xx - cx) <= neck_half_px) & (yy >= cy) & (yy <= neck_bottom_y)
    eyelet_solid = (dist <= r_out_px) | neck
    eyelet_hole = dist <= r_hole_px

    # Weld strictly onto L00 (backplate) with smooth rounded fillet shoulders — NEVER modify L01+!
    orig_0 = out[0]
    merged = orig_0 | eyelet_solid
    # Gentle local concave fillet smoothing at the eyelet-to-crown junction
    f_r = max(2, int(round(1.2 * ppm_f)))
    fy0 = max(0, int(cy))
    fy1 = min(H, int(neck_bottom_y) + 2 * f_r + 2)
    fx0 = max(0, int(cx - r_out_px) - 2 * f_r - 2)
    fx1 = min(W, int(cx + r_out_px) + 2 * f_r + 2)
    if fy1 > fy0 and fx1 > fx0:
        k_fil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * f_r + 1, 2 * f_r + 1))
        roi_cl = cv2.morphologyEx(merged[fy0:fy1, fx0:fx1].astype(np.uint8), cv2.MORPH_CLOSE, k_fil) > 0
        merged[fy0:fy1, fx0:fx1] |= roi_cl

    max_pocket_px = int(round(20.0 * ppm_f * ppm_f))
    orig_holes = binary_fill_holes(orig_0) & (~orig_0)
    new_holes = (binary_fill_holes(merged) & (~merged)) & (~orig_holes)
    if new_holes.any():
        nh, cch, sth, _ = cv2.connectedComponentsWithStats(new_holes.astype(np.uint8), connectivity=8)
        for lbl in range(1, nh):
            if int(sth[lbl, cv2.CC_STAT_AREA]) <= max_pocket_px:
                merged |= (cch == lbl)
    out[0] = _keep_largest_cc(merged & (~eyelet_hole))

    if tight_crop_top:
        union_after = np.zeros((H, W), dtype=bool)
        for m in out:
            union_after |= m
        ys_a, xs_a = np.where(union_after)
        if len(ys_a) > 0:
            y_trim = int(ys_a.min())
            x_lo_trim = int(xs_a.min()) if (extra_left > 0 or extra_right > 0) else 0
            x_hi_trim = (int(xs_a.max()) + 1) if (extra_left > 0 or extra_right > 0) else W
            if y_trim > 0 or x_lo_trim > 0 or x_hi_trim < W:
                out = [m[y_trim:, x_lo_trim:x_hi_trim].copy() for m in out]
                shift_x -= float(x_lo_trim)
                shift_y -= float(y_trim)
                _shift_all_pens(-float(x_lo_trim), -float(y_trim))

    if return_shift:
        return out, shifted_pens, (float(shift_x), float(shift_y))
    return out, shifted_pens
