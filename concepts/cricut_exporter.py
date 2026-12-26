"""Own 1:1 Joy Xtra SVG compilation, drag-blade hardening, and printable ZIP bundle packaging."""
from __future__ import annotations

import math
import re
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from contracts import (
    BLADE_LIFTS_MAX,
    CRICUT_FINISH_MATERIAL_MAP,
    CUT_TIME_MAX_MIN,
    DEFAULT_ZONE_FOAM_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    MM_PER_PT,
    REQUIRED_BUNDLE_FILES,
    SVG_MAX_BYTES,
    SVG_MAX_KB,
    VALID_STYLE_PROFILES,
    VM_BLADE_OFFSET_MM,
    VM_DRAG_LOOP_MIN_RADIUS_MM,
    VM_DRAG_LOOP_MIN_SWEEP_DEG,
    VM_SWIVEL_ACUTE_FAIL_DEG,
    estimate_cut_time_min_raw,
    fmt_strip_mm,
    map_sub_stack_to_canonical_bonding,
    normalize_hex_color,
    normalize_palette_finishes,
    normalize_paper_finish,
    read_svg_compiled_dims_mm,
)
from vendor.py.audit_manufacturing_v7 import (
    IDENTITY_MAT,
    _measure_path_d,
    collect_svg_cut_and_pen_groups,
    parse_svg_mfg,
)
from vendor.py.exact_frame_fit_v2 import (
    _parse_d_to_abs_ops,
    compile_exact_scale_svg_v2,
    fit_svg_geometry_to_exact_viewbox,
)
from vendor.py.svg_design_space_validator import validate_svg_design_space_import
from vendor.py.svg_drag_blade_hardener import (
    _iter_cut_paths,
    audit_svg_blade_hazards,
    harden_svg_for_drag_blade,
)

_fmt_strip_mm = fmt_strip_mm


def _eval_cubic_samples_mm(
    coords: Tuple[float, ...],
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate cubic Bezier (x, y, x', y', x'', y'') at n_steps+1 uniform t samples in mm."""
    x0, y0, x1, y1, x2, y2, x3, y3 = coords
    t = np.linspace(0.0, 1.0, max(2, int(n_steps)) + 1, dtype=np.float64)
    u = 1.0 - t
    u2 = u * u
    t2 = t * t
    xs = (u2 * u) * x0 + (3.0 * u2 * t) * x1 + (3.0 * u * t2) * x2 + (t2 * t) * x3
    ys = (u2 * u) * y0 + (3.0 * u2 * t) * y1 + (3.0 * u * t2) * y2 + (t2 * t) * y3
    dx = 3.0 * (u2 * (x1 - x0) + 2.0 * u * t * (x2 - x1) + t2 * (x3 - x2))
    dy = 3.0 * (u2 * (y1 - y0) + 2.0 * u * t * (y2 - y1) + t2 * (y3 - y2))
    ddx = 6.0 * (u * (x2 - 2.0 * x1 + x0) + t * (x3 - 2.0 * x2 + x1))
    ddy = 6.0 * (u * (y2 - 2.0 * y1 + y0) + t * (y3 - 2.0 * y2 + y1))
    return xs, ys, dx, dy, ddx, ddy


def _split_abs_ops_into_subpaths(d_str: str) -> List[List[Tuple[str, Tuple[float, ...]]]]:
    """Split an SVG path d-string into per-subpath absolute ('M'|'L'|'C'|'Q'|'Z', coords) lists."""
    ops = _parse_d_to_abs_ops(d_str)
    subpaths: List[List[Tuple[str, Tuple[float, ...]]]] = []
    cur: List[Tuple[str, Tuple[float, ...]]] = []
    for op, coords in ops:
        if op == "M":
            if cur:
                subpaths.append(cur)
            cur = [(op, coords)]
        elif cur:
            cur.append((op, coords))
    if cur:
        subpaths.append(cur)
    return subpaths


def _ops_to_mm_prims(
    sub_ops: List[Tuple[str, Tuple[float, ...]]],
    mat: Tuple[float, ...] = IDENTITY_MAT,
) -> Tuple[List[Tuple[str, Tuple[float, ...], float]], bool]:
    """Convert one subpath's ops into millimeter ('LINE'|'CUBIC', coords_mm, length_mm) primitives."""
    a, b, c, d, e, f = mat

    def _pt_to_mm(px: float, py: float) -> Tuple[float, float]:
        return (a * px + c * py + e) * MM_PER_PT, (b * px + d * py + f) * MM_PER_PT

    def _cubic_arc_len_mm(x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float) -> float:
        px, py = x0, y0
        tot = 0.0
        for step in range(1, 9):
            t = step / 8.0
            u = 1.0 - t
            u2 = u * u
            t2 = t * t
            nx = (u2 * u) * x0 + (3.0 * u2 * t) * x1 + (3.0 * u * t2) * x2 + (t2 * t) * x3
            ny = (u2 * u) * y0 + (3.0 * u2 * t) * y1 + (3.0 * u * t2) * y2 + (t2 * t) * y3
            tot += math.hypot(nx - px, ny - py)
            px, py = nx, ny
        return tot

    prims: List[Tuple[str, Tuple[float, ...], float]] = []
    sx = sy = cx = cy = 0.0
    closed = False
    for op, coords in sub_ops:
        if op == "M":
            cx, cy = _pt_to_mm(coords[0], coords[1])
            sx, sy = cx, cy
        elif op == "L":
            nx, ny = _pt_to_mm(coords[0], coords[1])
            seg_len = math.hypot(nx - cx, ny - cy)
            if seg_len > 1e-6:
                prims.append(("LINE", (cx, cy, nx, ny), seg_len))
            cx, cy = nx, ny
        elif op == "C":
            x1, y1 = _pt_to_mm(coords[0], coords[1])
            x2, y2 = _pt_to_mm(coords[2], coords[3])
            x3, y3 = _pt_to_mm(coords[4], coords[5])
            arc_len = _cubic_arc_len_mm(cx, cy, x1, y1, x2, y2, x3, y3)
            if arc_len > 1e-6:
                prims.append(("CUBIC", (cx, cy, x1, y1, x2, y2, x3, y3), arc_len))
            cx, cy = x3, y3
        elif op == "Q":
            qx, qy = _pt_to_mm(coords[0], coords[1])
            x2, y2 = _pt_to_mm(coords[2], coords[3])
            c1x = cx + (2.0 / 3.0) * (qx - cx)
            c1y = cy + (2.0 / 3.0) * (qy - cy)
            c2x = x2 + (2.0 / 3.0) * (qx - x2)
            c2y = y2 + (2.0 / 3.0) * (qy - y2)
            arc_len = _cubic_arc_len_mm(cx, cy, c1x, c1y, c2x, c2y, x2, y2)
            if arc_len > 1e-6:
                prims.append(("CUBIC", (cx, cy, c1x, c1y, c2x, c2y, x2, y2), arc_len))
            cx, cy = x2, y2
        elif op == "Z":
            closed = True
            gap = math.hypot(sx - cx, sy - cy)
            if gap > 1e-6:
                prims.append(("LINE", (cx, cy, sx, sy), gap))
            cx, cy = sx, sy
    return prims, closed


def _prim_tan(prim: Tuple[str, Tuple[float, ...], float], at_end: bool) -> Optional[Tuple[float, float]]:
    """Return unit tangent vector at start or end of a ('LINE'|'CUBIC', coords, len) primitive."""
    kind, coords, _ = prim
    if kind == "LINE":
        dx, dy = coords[2] - coords[0], coords[3] - coords[1]
        mag = math.hypot(dx, dy)
        return (dx / mag, dy / mag) if mag > 1e-9 else None
    x0, y0, x1, y1, x2, y2, x3, y3 = coords
    cands = (
        ((3.0 * (x3 - x2), 3.0 * (y3 - y2)), (6.0 * (x3 - x1), 6.0 * (y3 - y1)), (x3 - x0, y3 - y0))
        if at_end
        else ((3.0 * (x1 - x0), 3.0 * (y1 - y0)), (6.0 * (x2 - x0), 6.0 * (y2 - y0)), (x3 - x0, y3 - y0))
    )
    for dx, dy in cands:
        mag = math.hypot(dx, dy)
        if mag > 1e-6:
            return (dx / mag, dy / mag)
    return None


def _subpath_has_kinematic_hazard(
    sub_ops: List[Tuple[str, Tuple[float, ...]]],
    mat: Tuple[float, ...] = IDENTITY_MAT,
    acute_ceil_deg: float = VM_SWIVEL_ACUTE_FAIL_DEG + 0.8,
    loop_r_mm: float = VM_DRAG_LOOP_MIN_RADIUS_MM + 0.005,
    loop_sweep_deg: float = VM_DRAG_LOOP_MIN_SWEEP_DEG - 8.0,
) -> bool:
    """Detect lever-chord acute corners (<28.8 deg) and sustained tight cubic drag loops (R<0.355mm over >=86 deg)."""
    prims, closed = _ops_to_mm_prims(sub_ops, mat=mat)
    if len(prims) < 2:
        return False
    has_cubic = any(p[0] == "CUBIC" for p in prims)
    eff_closed = closed or (
        math.hypot(prims[-1][1][-2] - prims[0][1][0], prims[-1][1][-1] - prims[0][1][1]) <= 0.10
    )

    # Fast pre-check: linear-only subpaths with all analytic angles >= acute_ceil_deg and edge len >= lever need no arc scan
    xs_list: List[float] = []
    ys_list: List[float] = []
    v_idxs: List[int] = []
    cubic_evals: Dict[int, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx_p, (kind, coords, plen) in enumerate(prims):
        v_idxs.append(0 if not xs_list else len(xs_list) - 1)
        if kind == "LINE":
            if not xs_list:
                xs_list.append(coords[0])
                ys_list.append(coords[1])
            xs_list.append(coords[2])
            ys_list.append(coords[3])
        else:
            n_st = max(4, min(160, int(math.ceil(plen / 0.05))))
            ev = _eval_cubic_samples_mm(coords, n_st)
            cubic_evals[idx_p] = ev
            cxs, cys = ev[0], ev[1]
            if not xs_list:
                xs_list.append(float(cxs[0]))
                ys_list.append(float(cys[0]))
            xs_list.extend(float(v) for v in cxs[1:])
            ys_list.extend(float(v) for v in cys[1:])

    xs = np.asarray(xs_list, dtype=np.float64)
    ys = np.asarray(ys_list, dtype=np.float64)
    cum_s = np.concatenate(([0.0], np.cumsum(np.hypot(np.diff(xs), np.diff(ys)))))
    total_s = float(cum_s[-1]) if len(cum_s) > 0 else 0.0

    def _pt_at(sq: float) -> Optional[Tuple[float, float]]:
        if total_s <= 1e-9:
            return None
        if eff_closed:
            sq = sq % total_s
        elif sq < 0.0 or sq > total_s:
            return None
        ii = max(0, min(len(cum_s) - 2, int(np.searchsorted(cum_s, sq, side="right")) - 1))
        seg = float(cum_s[ii + 1] - cum_s[ii])
        tt = 0.0 if seg <= 1e-12 else (sq - float(cum_s[ii])) / seg
        return float(xs[ii] + tt * (xs[ii + 1] - xs[ii])), float(ys[ii] + tt * (ys[ii + 1] - ys[ii]))

    def _chord_deg(s_c: float, vx: float, vy: float) -> Optional[float]:
        if total_s < 4.0 * VM_BLADE_OFFSET_MM:
            return None
        pb = _pt_at(s_c - VM_BLADE_OFFSET_MM)
        pf = _pt_at(s_c + VM_BLADE_OFFSET_MM)
        if pb is None or pf is None:
            return None
        bx, by = pb[0] - vx, pb[1] - vy
        fx, fy = pf[0] - vx, pf[1] - vy
        mb, mf = math.hypot(bx, by), math.hypot(fx, fy)
        if mb < 1e-6 or mf < 1e-6:
            return None
        return math.degrees(math.acos(max(-1.0, min(1.0, (bx * fx + by * fy) / (mb * mf)))))

    n_prims = len(prims)
    for k in range(n_prims):
        if k == 0 and not eff_closed:
            continue
        t_in = _prim_tan(prims[(k - 1) % n_prims], at_end=True)
        t_out = _prim_tan(prims[k], at_end=False)
        if t_in is None or t_out is None:
            continue
        dot_a = max(-1.0, min(1.0, (-t_in[0]) * t_out[0] + (-t_in[1]) * t_out[1]))
        ana_deg = math.degrees(math.acos(dot_a))
        vx, vy = prims[k][1][0], prims[k][1][1]
        c_deg = _chord_deg(float(cum_s[v_idxs[k]]), vx, vy)
        eff_deg = min(ana_deg, c_deg) if c_deg is not None else ana_deg
        if eff_deg < acute_ceil_deg:
            return True

    if not has_cubic:
        return False

    if len(cum_s) > 4 and total_s >= 4.0 * VM_BLADE_OFFSET_MM:
        cub_j_parts = [
            np.arange(v_idxs[p_i] + 1, v_idxs[p_i + 1] if (p_i + 1) < len(v_idxs) else len(xs) - 1, dtype=np.intp)
            for p_i, prim in enumerate(prims)
            if prim[0] == "CUBIC" and (v_idxs[p_i + 1] if (p_i + 1) < len(v_idxs) else len(xs) - 1) > v_idxs[p_i] + 1
        ]
        if cub_j_parts:
            j_all = np.concatenate(cub_j_parts)
            s_c_arr = cum_s[j_all]
            sq_b = s_c_arr - VM_BLADE_OFFSET_MM
            sq_f = s_c_arr + VM_BLADE_OFFSET_MM
            if eff_closed:
                sq_b = np.mod(sq_b, total_s)
                sq_f = np.mod(sq_f, total_s)
                in_b = np.ones(len(j_all), dtype=bool)
            else:
                in_b = (sq_b >= 0.0) & (sq_b <= total_s) & (sq_f >= 0.0) & (sq_f <= total_s)
            if np.any(in_b):
                j_v = j_all[in_b]
                sq_bv = sq_b[in_b]
                sq_fv = sq_f[in_b]
                max_i = len(cum_s) - 2
                ib = np.clip(np.searchsorted(cum_s, sq_bv, side="right") - 1, 0, max_i)
                if_ = np.clip(np.searchsorted(cum_s, sq_fv, side="right") - 1, 0, max_i)
                seg_b = cum_s[ib + 1] - cum_s[ib]
                seg_f = cum_s[if_ + 1] - cum_s[if_]
                tb = np.where(seg_b <= 1e-12, 0.0, (sq_bv - cum_s[ib]) / np.maximum(seg_b, 1e-12))
                tf = np.where(seg_f <= 1e-12, 0.0, (sq_fv - cum_s[if_]) / np.maximum(seg_f, 1e-12))
                pbx = xs[ib] + tb * (xs[ib + 1] - xs[ib]) - xs[j_v]
                pby = ys[ib] + tb * (ys[ib + 1] - ys[ib]) - ys[j_v]
                pfx = xs[if_] + tf * (xs[if_ + 1] - xs[if_]) - xs[j_v]
                pfy = ys[if_] + tf * (ys[if_ + 1] - ys[if_]) - ys[j_v]
                mb = np.hypot(pbx, pby)
                mf = np.hypot(pfx, pfy)
                valid_m = (mb >= 1e-6) & (mf >= 1e-6)
                if np.any(valid_m):
                    cos_thr = math.cos(math.radians(acute_ceil_deg))
                    dots = (pbx[valid_m] * pfx[valid_m] + pby[valid_m] * pfy[valid_m]) / (mb[valid_m] * mf[valid_m])
                    if bool(np.any(dots > cos_thr)):
                        return True

    cur_sweep = 0.0
    first_sweep = 0.0
    in_initial = True
    for k, prim in enumerate(prims):
        if k > 0:
            t_pe = _prim_tan(prims[k - 1], at_end=True)
            t_cs = _prim_tan(prim, at_end=False)
            if t_pe is not None and t_cs is not None:
                ang_k = math.degrees(math.acos(max(-1.0, min(1.0, (-t_pe[0]) * t_cs[0] + (-t_pe[1]) * t_cs[1]))))
                if ang_k < 150.0:
                    cur_sweep = 0.0
                    in_initial = False
        if prim[0] == "LINE":
            cur_sweep = 0.0
            in_initial = False
            continue
        cxs, cys, cdx, cdy, cddx, cddy = cubic_evals[k]
        seg_ds = np.hypot(np.diff(cxs), np.diff(cys))
        sp2 = cdx * cdx + cdy * cdy
        kappa = np.abs(cdx * cddy - cdy * cddx) / np.power(np.maximum(sp2, 1e-12), 1.5)
        mid_k = 0.5 * (kappa[:-1] + kappa[1:])
        for ds_j, kap_j in zip(seg_ds, mid_k):
            ds_f = float(ds_j)
            if ds_f <= 1e-9:
                continue
            kap_f = float(kap_j)
            r_j = (1.0 / kap_f) if kap_f > 1e-9 else 1e9
            if r_j < loop_r_mm:
                inc = math.degrees(kap_f * ds_f)
                cur_sweep += inc
                if in_initial:
                    first_sweep += inc
                if cur_sweep >= loop_sweep_deg:
                    return True
            else:
                cur_sweep = 0.0
                in_initial = False

    if eff_closed and first_sweep > 0.0 and cur_sweep > 0.0 and (not in_initial):
        t_le = _prim_tan(prims[-1], at_end=True)
        t_fs = _prim_tan(prims[0], at_end=False)
        if t_le is not None and t_fs is not None:
            ang_0 = math.degrees(math.acos(max(-1.0, min(1.0, (-t_le[0]) * t_fs[0] + (-t_le[1]) * t_fs[1]))))
            if ang_0 >= 150.0 and (first_sweep + cur_sweep) >= loop_sweep_deg:
                return True
    return False


def _linearize_subpath_ops_pt(sub_ops: List[Tuple[str, Tuple[float, ...]]], step_mm: float = 0.28) -> str:
    """Flatten one subpath's cubic/quad curves into a clean M/L/Z polyline string in pt."""
    pts: List[Tuple[float, float]] = []
    cx = cy = 0.0
    closed = False
    for op, coords in sub_ops:
        if op == "M":
            cx, cy = coords[0], coords[1]
            pts.append((cx, cy))
        elif op == "L":
            nx, ny = coords[0], coords[1]
            if math.hypot(nx - cx, ny - cy) * MM_PER_PT > 1e-6:
                pts.append((nx, ny))
                cx, cy = nx, ny
        elif op == "C":
            x1, y1, x2, y2, x3, y3 = coords
            l_mm = (
                math.hypot(x1 - cx, y1 - cy)
                + math.hypot(x2 - x1, y2 - y1)
                + math.hypot(x3 - x2, y3 - y2)
            ) * MM_PER_PT
            n_st = max(2, min(64, int(math.ceil(l_mm / step_mm))))
            for k in range(1, n_st + 1):
                t = k / float(n_st)
                u = 1.0 - t
                pts.append((
                    u * u * u * cx + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * x3,
                    u * u * u * cy + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * y3,
                ))
            cx, cy = x3, y3
        elif op == "Q":
            qx, qy, x2, y2 = coords
            l_mm = (math.hypot(qx - cx, qy - cy) + math.hypot(x2 - qx, y2 - qy)) * MM_PER_PT
            n_st = max(2, min(64, int(math.ceil(l_mm / step_mm))))
            for k in range(1, n_st + 1):
                t = k / float(n_st)
                u = 1.0 - t
                pts.append((
                    u * u * cx + 2.0 * u * t * qx + t * t * x2,
                    u * u * cy + 2.0 * u * t * qy + t * t * y2,
                ))
            cx, cy = x2, y2
        elif op == "Z":
            closed = True
    if not pts:
        return ""
    parts = [f"M {pts[0][0]:.3f} {pts[0][1]:.3f}"]
    for px, py in pts[1:]:
        parts.append(f"L {px:.3f} {py:.3f}")
    if closed:
        parts.append("Z")
    return " ".join(parts)


def _format_subpath_ops_pt(sub_ops: List[Tuple[str, Tuple[float, ...]]]) -> str:
    """Format a subpath's parsed absolute ops back to an SVG path d-string."""
    parts: List[str] = []
    for op, coords in sub_ops:
        if op == "Z":
            parts.append("Z")
        elif op in ("M", "L"):
            parts.append(f"{op} {coords[0]:.3f} {coords[1]:.3f}")
        elif op == "C":
            parts.append(
                f"C {coords[0]:.3f} {coords[1]:.3f} {coords[2]:.3f} {coords[3]:.3f} "
                f"{coords[4]:.3f} {coords[5]:.3f}"
            )
        elif op == "Q":
            parts.append(f"Q {coords[0]:.3f} {coords[1]:.3f} {coords[2]:.3f} {coords[3]:.3f}")
    return " ".join(parts)


def _count_svg_kinematic_hazards(
    svg_path: Path,
    text_layer_set: Optional[set[int]] = None,
) -> Tuple[int, List[Tuple[int, int, str, Tuple[float, ...], List[List[Tuple[str, Tuple[float, ...]]]]]]]:
    """Scan all Cut subpaths for lever-chord acute corners (<28.8 deg, or <34.2 deg on text layers) and tight cubic drag loops."""
    txt = svg_path.read_text(encoding="utf-8")
    n_bad = 0
    t_set = text_layer_set or set()
    path_edits: List[Tuple[int, int, str, Tuple[float, ...], List[List[Tuple[str, Tuple[float, ...]]]]]] = []
    for l_idx, ((d_start, d_end), d_str, cur_mat) in enumerate(_iter_cut_paths(txt)):
        subs = _split_abs_ops_into_subpaths(d_str)
        ceil_deg = 34.2 if (l_idx in t_set) else (VM_SWIVEL_ACUTE_FAIL_DEG + 0.8)
        bad_flags = [_subpath_has_kinematic_hazard(sub, mat=cur_mat, acute_ceil_deg=ceil_deg) for sub in subs]
        cnt = sum(1 for fl in bad_flags if fl)
        if cnt > 0:
            n_bad += cnt
            raw_chunks = (
                [c.strip() for c in re.split(r"(?=M)", d_str.strip()) if c.strip()]
                if (cur_mat == IDENTITY_MAT and "m" not in d_str)
                else []
            )
            new_chunks: List[str] = []
            for idx_s, (sub, is_bad) in enumerate(zip(subs, bad_flags)):
                if is_bad:
                    new_chunks.append(_linearize_subpath_ops_pt(sub, step_mm=0.28))
                elif raw_chunks and len(raw_chunks) == len(subs):
                    new_chunks.append(raw_chunks[idx_s])
                else:
                    new_chunks.append(_format_subpath_ops_pt(sub))
            path_edits.append((d_start, d_end, " ".join(c for c in new_chunks if c), cur_mat, subs))
    return n_bad, path_edits


def _audit_and_repair_svg_kinematic_hazards(
    svg_path: Path,
    target_w_mm: float,
    target_h_mm: float,
    text_layer_set: Optional[set[int]] = None,
    preserve_list: Optional[List[int]] = None,
) -> Tuple[int, bool]:
    """Surgically linearize + drag-blade-harden only subpaths with lever-chord acute or tight cubic-loop hazards."""
    n_bad, path_edits = _count_svg_kinematic_hazards(svg_path, text_layer_set=text_layer_set)
    if n_bad == 0:
        return 0, False
    txt = svg_path.read_text(encoding="utf-8")
    chunks: List[str] = []
    last = 0
    for d_start, d_end, new_d, _mat, _subs in path_edits:
        chunks.append(txt[last:d_start])
        chunks.append(new_d)
        last = d_end
    chunks.append(txt[last:])
    svg_path.write_text("".join(chunks), encoding="utf-8")
    eff_acute_rep = 34.5 if text_layer_set else 32.5
    harden_svg_for_drag_blade(
        str(svg_path),
        str(svg_path),
        micro_mm=0.30,
        acute_deg=eff_acute_rep,
        rdp_eps_mm=0.0,
        audit_report=False,
        allow_cubic_upgrade=False,
        preserve_layer_indices=preserve_list,
    )
    fit_svg_geometry_to_exact_viewbox(str(svg_path), target_w_mm, target_h_mm)
    rem_bad, _ = _count_svg_kinematic_hazards(svg_path, text_layer_set=text_layer_set)
    return rem_bad, True


def estimate_joy_xtra_mats(colors: List[str], target_w_mm: float, target_h_mm: float) -> int:
    """Estimate actual physical 8.5x11 Joy Xtra mats matching CriCanvas.wasm non-rotating layout."""
    if not colors:
        return 1
    gap = 3.0
    w = max(1.0, float(target_w_mm))
    h = max(1.0, float(target_h_mm))
    # CriCanvas.wasm does not rotate full portrait sheets (e.g., 5x7 = 1 per mat, never 2-up rotated!)
    fit_normal = int((JOY_XTRA_MAX_W_MM + gap) // (w + gap)) * int((JOY_XTRA_MAX_H_MM + gap) // (h + gap))
    per_mat = max(1, fit_normal)
    counts: Dict[str, int] = {}
    for c in colors:
        cu = str(c).strip().upper()
        counts[cu] = counts.get(cu, 0) + 1
    return max(1, sum(math.ceil(cnt / per_mat) for cnt in counts.values()))


_estimate_physical_joy_xtra_mats = estimate_joy_xtra_mats


def check_pre_export_budget(
    svg_path: Optional[Path | str] = None,
    svg_text: Optional[str] = None,
    colors: Optional[Sequence[str]] = None,
    target_w_mm: float = 0.0,
    target_h_mm: float = 0.0,
    min_mats: int = 0,
    soft_kb: float = 610.0,
    hard_kb: float = SVG_MAX_KB,
    soft_lifts: int = 1150,
    hard_lifts: int = BLADE_LIFTS_MAX,
    soft_cut_min: float = 33.5,
    hard_cut_min: float = CUT_TIME_MAX_MIN,
) -> Dict[str, Any]:
    """Audit pre-export / compiled SVG geometry against Joy Xtra hole, KB, lift, and cut-time ceilings."""
    svg_bytes = 0
    cut_path_m_raw = 0.0
    lifts = 0
    group_count = len(colors or [])

    if svg_path is not None and Path(svg_path).is_file():
        p = Path(svg_path)
        svg_bytes = p.stat().st_size
        mfg = parse_svg_mfg(str(p))
        cut_path_m_raw = float(mfg.get("cut_path_m_raw", mfg.get("cut_path_m", 0.0)))
        lifts = int(mfg.get("blade_lifts", 0))
    elif svg_text is not None:
        raw_txt = str(svg_text)
        svg_bytes = len(raw_txt.encode("utf-8"))
        try:
            root = ET.fromstring(raw_txt)
        except ET.ParseError:
            root = None
        if root is not None:
            cut_paths_found: List[str] = []

            def _walk(node: ET.Element, in_pen: bool = False) -> None:
                tag = node.tag.split("}")[-1].lower()
                nid = str(node.attrib.get("id") or "")
                op = str(node.attrib.get("data-operation") or "").strip().lower()
                is_pen = in_pen or op == "draw" or ("_Pen_" in nid and not nid.endswith("_PenGroup"))
                if tag in ("defs", "clippath", "mask"):
                    return
                if tag == "path" and not is_pen:
                    d_val = node.attrib.get("d")
                    if d_val:
                        cut_paths_found.append(d_val)
                for ch in node:
                    _walk(ch, is_pen)

            _walk(root, False)
            if group_count <= 0:
                group_count = len(cut_paths_found)
            for d_val in cut_paths_found:
                len_pt, sub_lifts = _measure_path_d(d_val, IDENTITY_MAT)
                cut_path_m_raw += (len_pt * MM_PER_PT) / 1000.0
                lifts += int(sub_lifts)

    if colors:
        phys_mats = max(_estimate_physical_joy_xtra_mats(list(colors), target_w_mm, target_h_mm), int(min_mats or 0))
    else:
        phys_mats = max(1, int(min_mats or 0))

    est_svg_kb = svg_bytes / 1024.0
    est_min_raw = estimate_cut_time_min_raw(cut_path_m_raw, lifts, phys_mats)
    est_cut_s = est_min_raw * 60.0
    inner_holes = max(0, lifts - max(0, group_count))

    soft_violations: List[str] = []
    hard_violations: List[str] = []
    if est_svg_kb > float(soft_kb):
        soft_violations.append(f"est_svg_kb {est_svg_kb:.1f} > {float(soft_kb):.1f}")
    if lifts > int(soft_lifts):
        soft_violations.append(f"blade_lifts {lifts} > {int(soft_lifts)}")
    if est_min_raw > float(soft_cut_min):
        soft_violations.append(f"est_cut_min {est_min_raw:.2f} > {float(soft_cut_min):.2f}")

    if est_svg_kb > float(hard_kb):
        hard_violations.append(f"est_svg_kb {est_svg_kb:.1f} > {float(hard_kb):.1f}")
    if lifts > int(hard_lifts):
        hard_violations.append(f"blade_lifts {lifts} > {int(hard_lifts)}")
    if est_min_raw > float(hard_cut_min):
        hard_violations.append(f"est_cut_min {est_min_raw:.2f} > {float(hard_cut_min):.2f}")

    return {
        "hole_count": int(lifts),
        "inner_hole_count": int(inner_holes),
        "blade_lifts": int(lifts),
        "est_svg_kb": round(est_svg_kb, 2),
        "est_cut_s": round(est_cut_s, 1),
        "est_cut_min": round(est_min_raw, 2),
        "mat_swaps": int(phys_mats),
        "within_soft_budget": len(soft_violations) == 0,
        "within_hard_budget": len(hard_violations) == 0,
        "soft_violations": soft_violations,
        "hard_violations": hard_violations,
    }


def compile_svg(
    masks: List[Any],
    colors: List[str],
    layer_names: List[str],
    bondings: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    ppm: float,
    target_w_mm: float,
    target_h_mm: float,
    raw_svg_path: Path,
    hard_svg_path: Path,
    min_mats: int = 0,
    vector_layer_paths_pt: Optional[List[Any]] = None,
    vector_rings_mm: Optional[List[Any]] = None,
    text_layer_indices: Optional[List[int]] = None,
    style_profile: str = "classic",
    contour_layer_indices: Optional[List[int]] = None,
    preserve_layer_indices: Optional[List[int]] = None,
    palette_locked: bool = False,
) -> Dict[str, Any]:
    """Compile stack to exact-scale 1:1 mm SVG, harden drag-blade corners, and clean up temporary raw SVG."""
    canon_style = str(style_profile or "classic").strip().lower()
    if canon_style not in VALID_STYLE_PROFILES:
        canon_style = "classic"
    if preserve_layer_indices is not None:
        preserved_set = {int(i) for i in preserve_layer_indices}
    elif contour_layer_indices is not None:
        preserved_set = {int(i) for i in contour_layer_indices}
    elif canon_style == "contour_relief" and vector_rings_mm:
        preserved_set = {i for i, rings in enumerate(vector_rings_mm) if rings}
    else:
        preserved_set = set()
    text_set = {int(i) for i in text_layer_indices} if text_layer_indices else set()
    preserve_list = sorted(preserved_set) if preserved_set else None

    stack_stub: Dict[str, Any] = {
        "masks": masks,
        "colors": colors,
        "layer_names": layer_names,
        "bondings": bondings,
        "pen_draw_paths": pen_draw_paths,
        "ppm": ppm,
        "palette_locked": bool(palette_locked),
    }
    if vector_layer_paths_pt is not None:
        stack_stub["vector_layer_paths_pt"] = vector_layer_paths_pt
    if vector_rings_mm is not None:
        stack_stub["vector_rings_mm"] = vector_rings_mm
    if text_layer_indices is not None:
        stack_stub["text_layer_indices"] = [int(i) for i in text_layer_indices]
    compile_exact_scale_svg_v2(stack_stub, str(raw_svg_path), target_w_mm, target_h_mm)
    pre_budget = check_pre_export_budget(
        svg_path=raw_svg_path,
        colors=colors,
        target_w_mm=target_w_mm,
        target_h_mm=target_h_mm,
        min_mats=min_mats,
    )
    # Adaptive RDP simplification keeps complex 14-layer photos within canonical Joy Xtra ceilings while retaining best pass
    best_tmp = Path(str(hard_svg_path) + ".best.tmp")
    best_score = None
    best_mfg: Dict[str, Any] = {}
    max_kb = SVG_MAX_KB - 40.0
    max_min = 33.5 if preserved_set else (CUT_TIME_MAX_MIN - 1.0)
    max_lifts = BLADE_LIFTS_MAX - 50
    phys_mats = max(_estimate_physical_joy_xtra_mats(colors, target_w_mm, target_h_mm), int(min_mats or 0))
    eps_schedule = (0.0, 0.08, 0.14, 0.22, 0.32, 0.42) if preserved_set else (0.08, 0.14, 0.22, 0.32, 0.42)
    try:
        for eps_mm in eps_schedule:
            harden_svg_for_drag_blade(
                str(raw_svg_path),
                str(hard_svg_path),
                rdp_eps_mm=eps_mm,
                audit_report=False,
                preserve_layer_indices=preserve_list,
            )
            # Re-fit final hardened coordinates cleanly to [0, target_w_pt] x [0, target_h_pt] -> exact 0.000mm scale error!
            fit_svg_geometry_to_exact_viewbox(str(hard_svg_path), target_w_mm, target_h_mm)
            # ALWAYS re-audit blade hazards AFTER coordinate refitting so scaling can never sneak hairpins/jitter past!
            post_audit = audit_svg_blade_hazards(str(hard_svg_path))
            if int(post_audit["hairpin_corners"]) > 0 or int(post_audit["micro_jitter_segs"]) > 0:
                harden_svg_for_drag_blade(
                    str(hard_svg_path),
                    str(hard_svg_path),
                    rdp_eps_mm=0.0,
                    audit_report=False,
                    preserve_layer_indices=preserve_list,
                )
                fit_svg_geometry_to_exact_viewbox(str(hard_svg_path), target_w_mm, target_h_mm)
                post_audit = audit_svg_blade_hazards(str(hard_svg_path))
            if int(post_audit["hairpin_corners"]) > 0 or int(post_audit["micro_jitter_segs"]) > 0:
                harden_svg_for_drag_blade(
                    str(hard_svg_path),
                    str(hard_svg_path),
                    micro_mm=0.30,
                    acute_deg=31.0,
                    rdp_eps_mm=0.0,
                    audit_report=False,
                    allow_cubic_upgrade=False,
                    preserve_layer_indices=preserve_list,
                )
                fit_svg_geometry_to_exact_viewbox(str(hard_svg_path), target_w_mm, target_h_mm)
                post_audit = audit_svg_blade_hazards(str(hard_svg_path))
            kinematic_hazards, kin_repaired = _audit_and_repair_svg_kinematic_hazards(
                Path(hard_svg_path),
                target_w_mm,
                target_h_mm,
                text_layer_set=text_set,
                preserve_list=preserve_list,
            )
            if kin_repaired:
                post_audit = audit_svg_blade_hazards(str(hard_svg_path))
            svg_bytes = Path(hard_svg_path).stat().st_size
            svg_kb_raw = svg_bytes / 1024.0
            hairpins = int(post_audit.get("hairpin_corners", 0))
            micro_j = int(post_audit.get("micro_jitter_segs", 0))
            open_cuts = int(post_audit.get("open_cut_subpaths", 0))
            mfg = parse_svg_mfg(str(hard_svg_path))
            cut_path_m_raw = float(mfg.get("cut_path_m_raw", mfg.get("cut_path_m", 0.0)))
            lifts = int(mfg.get("blade_lifts", 0))
            est_min_raw = estimate_cut_time_min_raw(cut_path_m_raw, lifts, phys_mats)
            mfg["mat_swaps"] = phys_mats
            mfg["est_cut_min"] = round(est_min_raw, 1)
            passes_hard = (
                svg_bytes <= SVG_MAX_BYTES
                and est_min_raw <= CUT_TIME_MAX_MIN
                and lifts <= BLADE_LIFTS_MAX
            )
            passes_all = (
                passes_hard
                and svg_kb_raw <= max_kb
                and hairpins == 0
                and micro_j == 0
                and open_cuts == 0
                and kinematic_hazards == 0
                and est_min_raw <= max_min
                and lifts <= max_lifts
            )
            rank = (
                0 if passes_all else 1,
                hairpins + micro_j + open_cuts + kinematic_hazards,
                0 if passes_hard else 1,
                max(0.0, svg_kb_raw - max_kb) + max(0.0, est_min_raw - max_min) * 10.0 + max(0, lifts - max_lifts),
                eps_mm,
            )
            if best_score is None or rank < best_score:
                best_score = rank
                best_mfg = mfg
                shutil.copyfile(str(hard_svg_path), str(best_tmp))
            if passes_all:
                break
        if best_tmp.is_file():
            best_tmp.replace(hard_svg_path)
    finally:
        if best_tmp.is_file():
            best_tmp.unlink(missing_ok=True)
        raw_p = Path(raw_svg_path)
        if raw_p.is_file():
            raw_p.unlink(missing_ok=True)
    svg_dims = read_svg_compiled_dims_mm(Path(hard_svg_path))
    compiled_w_mm, compiled_h_mm = (
        svg_dims if svg_dims is not None else (round(float(target_w_mm), 4), round(float(target_h_mm), 4))
    )
    best_mfg["compiled_w_mm"] = compiled_w_mm
    best_mfg["compiled_h_mm"] = compiled_h_mm
    post_budget = check_pre_export_budget(
        svg_path=hard_svg_path,
        colors=colors,
        target_w_mm=target_w_mm,
        target_h_mm=target_h_mm,
        min_mats=min_mats,
    )
    best_mfg["pre_export_budget"] = pre_budget
    best_mfg["post_export_budget"] = post_budget
    ds_report = validate_svg_design_space_import(
        hard_svg_path,
        require_cricut_attrs=True,
        palette_locked=bool(palette_locked),
    )
    best_mfg["design_space_import"] = ds_report
    if not ds_report.get("ok"):
        err_msgs = [
            f"[{iss.get('code')}] {iss.get('layer_id') or 'SVG'}: {iss.get('message')}"
            for iss in (ds_report.get("issues") or [])
            if iss.get("severity") == "ERROR"
        ]
        raise RuntimeError(
            "Compiled SVG failed Cricut Design Space import validation: "
            + ("; ".join(err_msgs[:5]) or "unknown Design Space contract error")
        )
    return {
        "svg_path": str(hard_svg_path),
        "mfg": best_mfg,
        "compiled_w_mm": compiled_w_mm,
        "compiled_h_mm": compiled_h_mm,
        "pre_export_budget": pre_budget,
        "post_export_budget": post_budget,
    }


def advise_cut(
    svg_path: Path,
    colors: List[str],
    target_w_mm: float,
    target_h_mm: float,
) -> Dict[str, Any]:
    """Fast deterministic (<100 ms) Joy Xtra cut-time, bezier smoothness, and lift-hotspot advisor."""
    p = Path(svg_path)
    if not p.is_file():
        return {
            "est_cut_min": 0.0,
            "blade_lifts": 0,
            "mats": estimate_joy_xtra_mats(colors, target_w_mm, target_h_mm),
            "svg_kb": 0.0,
            "cubic_bezier_segs": 0,
            "line_segs": 0,
            "cubic_bezier_ratio": 0.0,
            "hairpin_corners": 0,
            "micro_jitter_segs": 0,
            "highest_lift_layers": [],
        }
    svg_kb = round(p.stat().st_size / 1024.0, 2)
    mfg = parse_svg_mfg(str(p))
    haz = audit_svg_blade_hazards(str(p))
    mats = estimate_joy_xtra_mats(colors, target_w_mm, target_h_mm)
    cut_m_raw = float(mfg.get("cut_path_m_raw", mfg.get("cut_path_m", 0.0)))
    lifts = int(mfg.get("blade_lifts", 0))
    est_cut_min = round(estimate_cut_time_min_raw(cut_m_raw, lifts, mats), 1)
    c_segs = int(mfg.get("cubic_bezier_segs", 0))
    l_segs = int(mfg.get("line_segs", 0))
    total_segs = max(1, c_segs + l_segs)
    bezier_ratio = round(float(c_segs) / float(total_segs), 4)

    # Per-layer lift hotspots for surgical cut-budget simplification
    layer_lifts: List[Dict[str, Any]] = []
    try:
        root = ET.fromstring(p.read_text(encoding="utf-8"))
        svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=IDENTITY_MAT)
        for gid, shapes in svg_struct.get("cut_groups", []):
            g_lifts = 0
            g_pt = 0.0
            for el, mat in shapes:
                d = el.attrib.get("d")
                if d:
                    seg_pt, seg_lifts = _measure_path_d(d, mat=mat)
                    g_pt += seg_pt
                    g_lifts += seg_lifts
            layer_lifts.append({
                "layer_id": str(gid),
                "lifts": int(g_lifts),
                "cut_m": round((g_pt * MM_PER_PT) / 1000.0, 3),
            })
        layer_lifts.sort(key=lambda x: (-x["lifts"], -x["cut_m"]))
    except Exception:
        layer_lifts = []

    return {
        "est_cut_min": est_cut_min,
        "blade_lifts": lifts,
        "mats": int(mats),
        "svg_kb": svg_kb,
        "cubic_bezier_segs": c_segs,
        "line_segs": l_segs,
        "cubic_bezier_ratio": bezier_ratio,
        "hairpin_corners": int(haz.get("hairpin_corners", 0)),
        "micro_jitter_segs": int(haz.get("micro_jitter_segs", 0)),
        "highest_lift_layers": layer_lifts[:5],
    }


def _resolve_exporter_swatch_material(
    swatch: Dict[str, Any],
    fin_map: Dict[str, str],
) -> Tuple[str, str]:
    """Resolve canonical finish and Cricut Joy Xtra material setting for a swatch row."""
    finish = ""
    for key in ("swatch_hex", "orig_hex"):
        raw = swatch.get(key)
        if isinstance(raw, str) and raw.strip():
            try:
                hx = normalize_hex_color(raw)
            except ValueError:
                continue
            if hx in fin_map:
                finish = fin_map[hx]
                break
    if not finish:
        raw_fin = swatch.get("finish")
        if isinstance(raw_fin, str) and raw_fin.strip():
            try:
                finish = normalize_paper_finish(raw_fin)
            except ValueError:
                finish = ""
    if not finish:
        finish = "matte"
    return finish, CRICUT_FINISH_MATERIAL_MAP.get(finish, CRICUT_FINISH_MATERIAL_MAP["matte"])


def package_zip(
    project_dir: Path,
    project_id: str,
    spec_dict: Dict[str, Any],
    layers: int,
    mats: int,
    pen_layers: int,
    est_cut_min: float,
    est_cost_usd: float,
    qa_score: str,
    qa_overall: str,
    swatches: List[Dict[str, Any]],
    placements: Optional[List[Dict[str, Any]]] = None,
    has_pinholes: bool = False,
    text_style: Optional[str] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    palette_locked: bool = False,
    style_profile: Optional[str] = None,
    zone_foam_mm: Optional[float] = None,
) -> Path:
    """Write Cricut Design Space + foam-tape assembly instructions and package bundle.zip."""
    effective_locked = bool(palette_locked or spec_dict.get("palette_locked", False))
    eff_style = str(style_profile or spec_dict.get("style_profile") or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    raw_zfm = zone_foam_mm if zone_foam_mm is not None else spec_dict.get("zone_foam_mm")
    if raw_zfm is None:
        for p in (placements or []):
            if p.get("zone_foam_mm") is not None:
                raw_zfm = p.get("zone_foam_mm")
                break
    eff_zone_foam_mm = float(raw_zfm if raw_zfm is not None else DEFAULT_ZONE_FOAM_MM)
    raw_finishes = palette_finishes if palette_finishes is not None else spec_dict.get("palette_finishes")
    try:
        fin_map = normalize_palette_finishes(raw_finishes) or {}
    except ValueError:
        fin_map = {}

    svg_txt = (project_dir / "cricut_joy_xtra.svg").read_text(encoding="utf-8") if (project_dir / "cricut_joy_xtra.svg").is_file() else ""
    mw = re.search(r'\bwidth="([0-9.]+)mm"', svg_txt)
    mh = re.search(r'\bheight="([0-9.]+)mm"', svg_txt)
    actual_w = float(mw.group(1)) if mw else float(spec_dict.get("w_mm", 0.0))
    actual_h = float(mh.group(1)) if mh else float(spec_dict.get("h_mm", 0.0))
    pen_ids = re.findall(r'id="([^"]*_Pen_#?[0-9A-Fa-f]{6})"', svg_txt)
    has_pen = bool(int(pen_layers or 0) > 0 or pen_ids)
    pl_by_idx = {int(p["layer_idx"]): p for p in (placements or [])}

    def _swatch_sub_stack(s_row: Dict[str, Any]) -> str:
        li = int(s_row.get("layer_idx", 0))
        pl_row = pl_by_idx.get(li, {})
        raw_sub = s_row.get("sub_stack_bonding") or pl_row.get("sub_stack_bonding")
        if raw_sub:
            return str(raw_sub).strip().upper()
        b_raw = str(s_row.get("bonding") or pl_row.get("bonding") or "FLAT_GLUE").strip().upper()
        return "FOAM_SPACER" if b_raw == "FOAM_TAPE" else b_raw

    has_flat_glue = any(map_sub_stack_to_canonical_bonding(_swatch_sub_stack(s), s.get("bonding", "FLAT_GLUE")) == "FLAT_GLUE" for s in swatches)
    has_adhesive_sheet = any(_swatch_sub_stack(s) == "ADHESIVE_SHEET" for s in swatches) or any(
        str(p.get("sub_stack_bonding") or "").strip().upper() == "ADHESIVE_SHEET" for p in (placements or [])
    )
    has_stencil_plaque = bool(
        str(text_style or "").strip().lower() == "stencil_cutout"
        or bool(re.search(r'id="[^"]*(?:Banner_Stencil|Greeting_Stencil|Stencil_Text|StencilText)[^"]*"', svg_txt, re.IGNORECASE))
    )

    spacer_notes: List[str] = []
    for p in (placements or []):
        sp_n = int(p.get("spacer_layers", 0))
        p_zone_mm = float(p.get("zone_foam_mm") or eff_zone_foam_mm)
        gap_mm = float(p.get("foam_gap_mm") or (sp_n * p_zone_mm))
        if sp_n > 1 or (sp_n >= 1 and p_zone_mm > 0.85):
            spacer_notes.append(
                f"- Foam Spacer Block (L{p['layer_idx']:02d}): Use a ~{gap_mm:.1f} mm thick craft-foam strip "
                f"(or {sp_n}x stacked {p_zone_mm:.1f} mm foam-tape squares) along the marked back zones so L{p['layer_idx']:02d} sits level above adjacent foreground layers."
            )

    glue_parts: List[str] = []
    if has_adhesive_sheet:
        glue_parts.append("double-sided adhesive sheets (ADHESIVE SHEET • FLUSH, 0.05 mm)")
    if has_flat_glue:
        glue_parts.append("precision tacky glue (for FLAT_GLUE layers)")
    glue_part = (" + " + " + ".join(glue_parts)) if glue_parts else ""
    has_non_seq_mount = any(
        p.get("mount_host_layer") is not None and int(p["mount_host_layer"]) != int(p["layer_idx"]) - 1
        for p in (placements or [])
        if int(p["layer_idx"]) > 0
    )

    is_led_mode = spec_dict.get("mode") == "led_lightbox"
    foam_unit_lbl = f"{eff_zone_foam_mm:.1f} mm" if (has_adhesive_sheet or abs(eff_zone_foam_mm - 0.8) > 0.05) else "0.8 mm"
    adh_line = (
        f"- Adhesive: {foam_unit_lbl} double-sided foam tape (2.5-3.0 mm perimeter strips only; 0 interior micro-dots in backlit window){glue_part}"
        if is_led_mode
        else f"- Adhesive: {foam_unit_lbl} double-sided foam tape (2.5-3.0 mm strips & 4.0 mm mini foam squares){glue_part}"
    )
    led_preview_lines: List[str] = []
    if is_led_mode:
        led_cut_fills = {
            hx.upper()
            for hx in re.findall(r'<path\b[^>]*\bfill="(#[0-9A-Fa-f]{6})"', svg_txt)
        }
        if len(led_cut_fills) > 1:
            led_preview_lines.append(
                "- LED Lightbox: Cut all sheets from 65 lb Warm Ivory cardstock; SVG layers are tinted back-to-front strictly for visual depth preview."
            )
        else:
            led_preview_lines.append(
                "- LED Lightbox: Cut all sheets from 65 lb Warm Ivory cardstock; fine outline strokes in the SVG are strictly for visual depth preview."
            )

    layer_materials: Dict[int, Tuple[str, str]] = {}
    mat_entries: List[Tuple[str, str, str, str]] = []
    seen_mat_hexes: set[str] = set()
    for s in swatches:
        li = int(s["layer_idx"])
        fin, mat_setting = _resolve_exporter_swatch_material(s, fin_map)
        layer_materials[li] = (fin, mat_setting)
        raw_hx = str(s.get("swatch_hex") or s.get("orig_hex") or "")
        try:
            norm_hx = normalize_hex_color(raw_hx) if raw_hx.strip() else raw_hx
        except ValueError:
            norm_hx = raw_hx.upper()
        if norm_hx and norm_hx not in seen_mat_hexes:
            seen_mat_hexes.add(norm_hx)
            mat_entries.append((norm_hx, str(s.get("swatch_name") or norm_hx), fin, mat_setting))
    has_glitter = any(fin == "glitter" for fin, _ in layer_materials.values()) or any(
        fin == "glitter" for fin in fin_map.values()
    )
    has_non_matte = any(fin != "matte" for fin, _ in layer_materials.values()) or any(
        fin != "matte" for fin in fin_map.values()
    )
    if has_non_matte:
        cardstock_lines = ["- Cardstock Finishes & Cricut Joy Xtra Material Settings (Per Mat):"]
        for m_idx, (hx, sname, fin, mat_setting) in enumerate(mat_entries, start=1):
            cardstock_lines.append(f"  * Mat {m_idx:02d}: {sname} ({hx}) [{fin}] -> {mat_setting}")
    else:
        cardstock_lines = [
            f"- Cardstock: 65-80 lb (176-216 gsm) {CRICUT_FINISH_MATERIAL_MAP['matte']} (solid-core matte)"
        ]
    if has_glitter:
        cardstock_lines.append(
            f"- Glitter Peel Guard: Glitter cardstock mats require structural peel necks >= {GLITTER_MIN_PEEL_NECK_MM:.2f} mm; peel slowly after cut."
        )
    if effective_locked:
        cardstock_lines.append("- Palette Mode: Strictly locked to user-owned cardstock swatches only.")

    lines = [
        f"VIBECUT ATELIER // CRICUT JOY XTRA CUT BUNDLE ({project_id})",
        f"Mode: {spec_dict.get('mode')} | Size: {actual_w:.2f} x {actual_h:.2f} mm",
        f"Layers: {layers} | Mats: {mats} | Pen Layers: {pen_layers}",
        f"Est. Cut Time: {est_cut_min} min | Est. Material Cost: ${est_cost_usd:.2f}",
        f"QA Certification: {qa_score} {qa_overall}",
        "",
        "RECOMMENDED MATERIALS:",
        *cardstock_lines,
        "- Mat: Cricut Joy Xtra LightGrip Mat (8.5 x 11 in) + Fine-Point Blade",
        adh_line,
        *led_preview_lines,
        "- Included Guides: preview_25d.png (front view), assembly_blueprint.png (back-side foam map), 3d_explorer.html",
        "",
        "CRICUT DESIGN SPACE IMPORT (4 STEPS):",
        "1. Upload cricut_joy_xtra.svg to Cricut Design Space (auto-sized 1:1 mm for Joy Xtra).",
        *(
            [
                "2. Layers L00..LNN are pre-grouped individually and every *_PenGroup is pre-attached (Draw *_Pen_<HEX> paired above Cut *_Cut) — do NOT ungroup *_PenGroup.",
                "3. Verify *_Pen_<HEX> shows Operation=Pen (0.40 mm Joy Fine-Point Pen) and *_Cut shows Operation=Basic Cut (only adjust manually if Design Space strips Cricut attributes).",
                f"   Pen Layers Detected: {', '.join(pen_ids)}" if pen_ids else f"   Pen Layers Detected: {int(pen_layers)} pen layer(s).",
            ]
            if has_pen
            else [
                "2. Layers L00..LNN are pre-grouped individually (all layers are Basic Cut; you may Ungroup only the top-level SVG import wrapper if needed).",
                "3. Confirm every layer L00..LNN is set to Basic Cut on its assigned cardstock color (distinct mat colors prevent accidental mat mixing).",
                "   Pen Layers Detected: none (all layers are Basic Cut).",
            ]
        ),
        "4. Click Make It -> On Mat -> 8.5 x 11 in LightGrip Mat.",
        "- Design Space Layer Order: The Canvas Layers Panel displays front-to-back (top layer -> L00), and Make It groups mats alphabetically by hex color. Always assemble back-to-front (L00 -> top layer).",
        "- Pre-Grouped Structure: Top-level L00..LNN layers are ordered L00 (back) -> LNN (front) in the SVG with distinct per-layer mat colors (unless palette-locked or compact monochrome) and Attached *_PenGroup Draw+Cut pairs.",
        "",
        "PHYSICAL ASSEMBLY ERGONOMICS:",
        *(
            ["- Alignment Pins: Thread two 1.8 mm toothpicks/dowels through the corner registration pinholes across all layers while stacking."]
            if has_pinholes
            else (
                [
                    "- Stack Alignment: Align full-silhouette base layers from L00 forward; position partial/floating accent layers onto their listed host layer using preview_25d.png and pen placement guides."
                    if has_pen
                    else "- Stack Alignment: Align full-silhouette base layers from L00 forward; position partial/floating accent layers onto their listed host layer using preview_25d.png and assembly_blueprint.png."
                ]
                if has_non_seq_mount
                else ["- Stack Alignment: Align outer silhouette edges carefully from L00 (back) forward."]
            )
        ),
        "- Foam Blueprint Orientation: assembly_blueprint.png shows the BACK side of each layer MIRRORED HORIZONTALLY (flip each cutout left-to-right face-down). CYAN = human-sized foam strips & 4 mm square pads (exact dimensions listed below); FLAT GLUE layers glue flush onto their listed host.",
        *spacer_notes,
        *(
            [
                "- Text Plaque: 2 single-piece sheets (solid dark backing + single-piece light stencil cutout front; zero loose letters — align edges and glue flat)."
            ]
            if has_stencil_plaque
            else (
                [
                    "- Loose Letters (FLAT_GLUE): Top letter cutouts are individual pieces; glue them onto the pen-drawn guide on the paired host layer."
                    if has_pen
                    else "- Loose Letters (FLAT_GLUE): Top letter cutouts are individual pieces; align and glue them onto the paired host banner layer using preview_25d.png and assembly_blueprint.png (cut-only silhouette alignment)."
                ]
                if (spec_dict.get("mode") in ("diecut_cake_topper", "diecut_ornament") and bool(spec_dict.get("custom_text")) and has_flat_glue)
                else []
            )
        ),
        "",
        "LAYER ASSEMBLY STACK (BACK TO FRONT):",
    ]
    for s in swatches:
        li = int(s["layer_idx"])
        pl = pl_by_idx.get(li, {})
        sp_n = int(s.get("spacer_layers", pl.get("spacer_layers", 0)))
        sub_stack = _swatch_sub_stack(s)
        canon_bonding = map_sub_stack_to_canonical_bonding(sub_stack, str(s.get("bonding", "FLAT_GLUE")))
        p_zone_mm = float(pl.get("zone_foam_mm") or eff_zone_foam_mm)
        sp_tag = (
            f" ({sp_n}x{p_zone_mm:.1f}mm spacer)"
            if (canon_bonding == "FOAM_TAPE" and (sp_n > 1 or abs(p_zone_mm - 0.8) > 0.05))
            else ""
        )
        dz_id = s.get("depth_zone_id") if s.get("depth_zone_id") is not None else pl.get("depth_zone_id")
        dz_tag = f" [Zone {dz_id}]" if dz_id is not None else ""
        bonding_lbl = f"{canon_bonding} (ADHESIVE SHEET • FLUSH)" if sub_stack == "ADHESIVE_SHEET" else canon_bonding
        host = pl.get("mount_host_layer")
        host_tag = f" [Mount on L{int(host):02d}]" if host is not None else ""
        strips_raw = pl.get("strips", [])
        long_strips = [st for st in strips_raw if st.get("side") != "Pad"]
        pads_list = list(pl.get("pads", [])) + [st for st in strips_raw if st.get("side") == "Pad"]
        dots_list = pl.get("dots", [])
        adh_parts = []
        if long_strips:
            s_dims = ", ".join(
                f"{float(st.get('width_mm', 2.5)):.1f}x{_fmt_strip_mm(st['len_mm'])}mm"
                for st in long_strips
            )
            adh_parts.append(f"Strips: {s_dims}")
        pad_groups: Dict[str, int] = {}
        for pd in pads_list:
            pw = float(pd.get("width_mm", pd.get("w_mm", 4.0)))
            pl_mm = float(pd.get("len_mm", pd.get("h_mm", pw)))
            lbl = f"{pw:.1f}x{pl_mm:.1f}mm"
            pad_groups[lbl] = pad_groups.get(lbl, 0) + 1
        if dots_list:
            dot_mm = float(pl.get("dot_d_mm", 4.0) or 4.0)
            dlbl = f"{dot_mm:.1f}x{dot_mm:.1f}mm"
            pad_groups[dlbl] = pad_groups.get(dlbl, 0) + len(dots_list)
        if pad_groups:
            p_dims = ", ".join(
                f"{cnt}x {lbl}" if cnt > 1 else lbl
                for lbl, cnt in pad_groups.items()
            )
            adh_parts.append(f"Pads: {p_dims}")
        adh_tag = (" | " + " | ".join(adh_parts)) if adh_parts else ""
        _, mat_setting = layer_materials.get(li, ("matte", CRICUT_FINISH_MATERIAL_MAP["matte"]))
        lines.append(f"  L{li:02d}: {s['swatch_name']} ({s['swatch_hex']}) [{mat_setting}] - {bonding_lbl}{sp_tag}{dz_tag}{host_tag}{adh_tag}")

    instr_path = project_dir / "CRICUT_INSTRUCTIONS.txt"
    instr_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    for fname in REQUIRED_BUNDLE_FILES:
        if not (project_dir / fname).is_file():
            raise RuntimeError(f"Missing required bundle artifact: {fname}")

    zip_path = project_dir / "bundle.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname in REQUIRED_BUNDLE_FILES:
            zf.write(project_dir / fname, arcname=fname)
    return zip_path
