import bisect, json, math, os, re
from collections import deque
import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import Polygon, MultiPolygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from contracts import MM_PER_PT, PT_PER_MM


# ===========================================================================
# 1. REPAIRED PHILIP SCHNEIDER CUBIC BEZIER FITTER + TRUE HAUSDORFF VERIFIER
#    + RAW-INPUT verify_opposite_winding & MULTI-COLLISION HEX UTILITY
# ===========================================================================
def _b0(u): return (1.0 - u) ** 3
def _b1(u): return 3.0 * u * (1.0 - u) ** 2
def _b2(u): return 3.0 * (u ** 2) * (1.0 - u)
def _b3(u): return u ** 3


def _eval_cubic(p0, p1, p2, p3, u):
    u = np.asarray(u, dtype=float)[:, None]
    return _b0(u) * p0 + _b1(u) * p1 + _b2(u) * p2 + _b3(u) * p3


def _chord_length_params(pts):
    d = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(d)])
    if u[-1] > 1e-12:
        u /= u[-1]
    return u


def _unit(v):
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _point_to_polyline_max_dist(query_pts, poly_pts):
    a = poly_pts[:-1]
    b = poly_pts[1:]
    ab = b - a
    ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
    ap = query_pts[:, None, :] - a[None, :, :]
    t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
    proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
    d2 = np.sum((query_pts[:, None, :] - proj) ** 2, axis=2)
    return float(np.sqrt(np.min(d2, axis=1).max()))


def _fit_single_cubic(pts, t_left, t_right, u):
    p0, p3 = pts[0], pts[-1]
    a1 = _b1(u)[:, None] * t_left[None, :]
    a2 = _b2(u)[:, None] * t_right[None, :]
    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))
    rhs = pts - ((_b0(u) + _b1(u))[:, None] * p0 + (_b2(u) + _b3(u))[:, None] * p3)
    x0 = float(np.sum(a1 * rhs))
    x1 = float(np.sum(a2 * rhs))
    det = c00 * c11 - c01 * c01
    if abs(det) > 1e-9:
        alpha_l = (c11 * x0 - c01 * x1) / det
        alpha_r = (c00 * x1 - c01 * x0) / det
    else:
        alpha_l = alpha_r = -1.0
    seg_len = float(np.linalg.norm(p3 - p0))
    eps = 1e-6 * max(seg_len, 1.0)
    if alpha_l < eps or alpha_r < eps or alpha_l > seg_len * 1.15 or alpha_r > seg_len * 1.15:
        alpha_l = alpha_r = seg_len / 3.0
    return p0, p0 + t_left * alpha_l, p3 + t_right * alpha_r, p3


def _chain_to_lines(pts):
    return [("L", pts[k], pts[k + 1]) for k in range(len(pts) - 1)]


def _endpoint_tangent(pts, from_start=True, window_pt=1.5):
    if len(pts) <= 2:
        return _unit(pts[1] - pts[0]) if from_start else _unit(pts[-2] - pts[-1])
    if from_start:
        p0 = pts[0]
        acc = 0.0
        idx = 1
        while idx < len(pts) - 1:
            acc += float(np.linalg.norm(pts[idx] - pts[idx - 1]))
            if acc >= window_pt:
                break
            idx += 1
        return _unit(pts[idx] - p0)
    else:
        pN = pts[-1]
        acc = 0.0
        idx = len(pts) - 2
        while idx > 0:
            acc += float(np.linalg.norm(pts[idx + 1] - pts[idx]))
            if acc >= window_pt:
                break
            idx -= 1
        return _unit(pts[idx] - pN)


def _fit_cubic_recursive_v2(pts, t_left, t_right, max_err, depth=0, max_depth=10):
    if len(pts) <= 2:
        return _chain_to_lines(pts)
    pA, pB = pts[0], pts[-1]
    ab = pB - pA
    ab_len = float(np.linalg.norm(ab))
    if ab_len > 1e-6:
        ap = pts - pA
        t_proj = np.clip((ap[:, 0] * ab[0] + ap[:, 1] * ab[1]) / (ab_len * ab_len), 0.0, 1.0)
        proj = pA + t_proj[:, None] * ab[None, :]
        chord_err = float(np.linalg.norm(pts - proj, axis=1).max())
        if chord_err <= max_err * 0.45:
            return [("L", pA, pB)]
    elif ab_len <= 1e-6 and len(pts) <= 3:
        return _chain_to_lines(pts)

    u = _chord_length_params(pts)
    p0, p1, p2, p3 = _fit_single_cubic(pts, t_left, t_right, u)
    pred = _eval_cubic(p0, p1, p2, p3, u)
    errs = np.linalg.norm(pts - pred, axis=1)
    split = int(np.argmax(errs))
    v2c_err = float(errs[split])

    strict_tol = max(0.05, max_err - 0.04)
    if v2c_err <= strict_tol:
        u_dense = np.linspace(0.0, 1.0, 25)
        c_dense = _eval_cubic(p0, p1, p2, p3, u_dense)
        c2p_err = _point_to_polyline_max_dist(c_dense, pts)
        if c2p_err <= strict_tol:
            return [("C", p0, p1, p2, p3)]
        split = len(pts) // 2

    if depth >= max_depth or len(pts) <= 3:
        return _chain_to_lines(pts)

    split = max(1, min(len(pts) - 2, split))
    t_mid = _unit(pts[split - 1] - pts[split + 1])
    return (
        _fit_cubic_recursive_v2(pts[:split + 1], t_left, t_mid, max_err, depth + 1, max_depth)
        + _fit_cubic_recursive_v2(pts[split:], -t_mid, t_right, max_err, depth + 1, max_depth)
    )


def _detect_macro_corners_arclength(pts, corner_deg=42.0, window_pt=2.84):
    n = len(pts)
    if n < 4:
        return [0]
    seg_lens = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
    perim = float(seg_lens.sum())
    win = max(perim * 0.18, 0.5) if perim < window_pt * 2.5 else window_pt

    s_single = np.concatenate([[0.0], np.cumsum(seg_lens)])
    s_3 = np.concatenate([s_single[:-1], s_single[:-1] + perim, s_single + 2.0 * perim])
    pts_3 = np.vstack([pts, pts, pts, pts[:1]])
    s_mid = s_single[:-1] + perim

    def _sample_at(s_query):
        idx = np.clip(np.searchsorted(s_3, s_query, side="right") - 1, 0, len(pts_3) - 2)
        ds = np.maximum(s_3[idx + 1] - s_3[idx], 1e-12)
        alpha = np.clip((s_query - s_3[idx]) / ds, 0.0, 1.0)
        return pts_3[idx] + alpha[:, None] * (pts_3[idx + 1] - pts_3[idx])

    p_prev = _sample_at(s_mid - win)
    p_next = _sample_at(s_mid + win)
    v_in = pts - p_prev
    v_out = p_next - pts
    n_in = np.maximum(np.linalg.norm(v_in, axis=1, keepdims=True), 1e-12)
    n_out = np.maximum(np.linalg.norm(v_out, axis=1, keepdims=True), 1e-12)
    turn_deg = np.degrees(np.arccos(np.clip(np.sum((v_in / n_in) * (v_out / n_out), axis=1), -1.0, 1.0)))

    e_prev = pts - np.roll(pts, 1, axis=0)
    e_next = np.roll(pts, -1, axis=0) - pts
    l_prev = np.linalg.norm(e_prev, axis=1)
    l_next = np.linalg.norm(e_next, axis=1)
    long_both = (l_prev >= win * 0.75) & (l_next >= win * 0.75)
    cos_loc = np.clip(
        np.sum((e_prev / np.maximum(l_prev[:, None], 1e-12)) * (e_next / np.maximum(l_next[:, None], 1e-12)), axis=1),
        -1.0, 1.0,
    )
    loc_deg = np.degrees(np.arccos(cos_loc))
    eff_deg = np.where(long_both, np.maximum(turn_deg, loc_deg), turn_deg)

    cand = np.where(eff_deg >= corner_deg)[0]
    if len(cand) == 0:
        return [0]
    order = cand[np.argsort(-eff_deg[cand])]
    chosen = []
    chosen_s = []
    nms_rad = win * 0.85
    for idx in order:
        si = float(s_single[idx])
        if not chosen_s:
            chosen.append(int(idx))
            chosen_s.append(si)
            continue
        pos = bisect.bisect_left(chosen_s, si)
        s_prev = chosen_s[pos - 1] if pos > 0 else (chosen_s[-1] - perim)
        s_next = chosen_s[pos] if pos < len(chosen_s) else (chosen_s[0] + perim)
        if (si - s_prev) >= nms_rad and (s_next - si) >= nms_rad:
            chosen.append(int(idx))
            chosen_s.insert(pos, si)
    chosen.sort()
    return chosen


def _bounded_smooth_chain(chain, max_disp_pt=0.22, n_iters=3):
    if len(chain) <= 4 or n_iters <= 0:
        return chain
    orig = chain.copy()
    cur = chain.copy()
    for _ in range(n_iters):
        nxt = cur.copy()
        nxt[1:-1] = 0.25 * cur[:-2] + 0.50 * cur[1:-1] + 0.25 * cur[2:]
        delta = nxt - orig
        dist = np.linalg.norm(delta, axis=1, keepdims=True)
        over = dist > max_disp_pt
        nxt = np.where(over, orig + delta * (max_disp_pt / np.maximum(dist, 1e-12)), nxt)
        cur = nxt
    return cur


def _sample_fitted_segs_dense(start_pt, segs, step_pt=0.5):
    out = [np.asarray(start_pt, dtype=float)]
    for seg in segs:
        if seg[0] == "L":
            p0, p1 = seg[1], seg[2]
            L = float(np.linalg.norm(p1 - p0))
            k = max(2, int(math.ceil(L / step_pt)))
            t = np.linspace(0.0, 1.0, k + 1)[1:]
            out.extend(p0[None, :] + t[:, None] * (p1 - p0)[None, :])
        else:
            p0, p1, p2, p3 = seg[1], seg[2], seg[3], seg[4]
            poly_len = (
                float(np.linalg.norm(p1 - p0))
                + float(np.linalg.norm(p2 - p1))
                + float(np.linalg.norm(p3 - p2))
            )
            k = max(4, int(math.ceil(poly_len / step_pt)))
            u = np.linspace(0.0, 1.0, k + 1)[1:]
            out.extend(_eval_cubic(p0, p1, p2, p3, u))
    return np.asarray(out, dtype=float)


def _sample_polyline_dense(ring_closed, step_pt=0.5):
    out = [ring_closed[0]]
    for i in range(len(ring_closed) - 1):
        p0, p1 = ring_closed[i], ring_closed[i + 1]
        L = float(np.linalg.norm(p1 - p0))
        if L < 1e-9:
            continue
        k = max(1, int(math.ceil(L / step_pt)))
        t = np.linspace(0.0, 1.0, k + 1)[1:]
        out.extend(p0[None, :] + t[:, None] * (p1 - p0)[None, :])
    return np.asarray(out, dtype=float)


def compute_bidirectional_hausdorff_pt(raw_closed, fit_dense, chunk=128):
    orig_dense = _sample_polyline_dense(raw_closed, step_pt=0.45)

    def _p2seg_max(queries, poly):
        worst = 0.0
        a = poly[:-1].astype(np.float32)
        b = poly[1:].astype(np.float32)
        ab = b - a
        ab2 = np.maximum(np.sum(ab * ab, axis=1), 1e-12)
        q_all = queries.astype(np.float32)
        c_sz = max(16, min(chunk, int(2_000_000 // max(len(a), 1))))
        for i in range(0, len(q_all), c_sz):
            q = q_all[i:i + c_sz]
            ap = q[:, None, :] - a[None, :, :]
            t = np.clip(np.sum(ap * ab[None, :, :], axis=2) / ab2[None, :], 0.0, 1.0)
            proj = a[None, :, :] + t[:, :, None] * ab[None, :, :]
            d2 = np.sum((q[:, None, :] - proj) ** 2, axis=2)
            worst = max(worst, float(np.sqrt(d2.min(axis=1).max())))
        return worst

    return max(_p2seg_max(fit_dense, raw_closed), _p2seg_max(orig_dense, fit_dense))


def fit_ring_to_spline_d_v2(
    coords, max_err_pt=0.35, corner_deg=42.0, window_mm=1.0,
    presmooth_raster=True, verify_hausdorff=False,
):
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
        return "", 0, 0, 0, 0.0

    window_pt = max(2.84, window_mm * PT_PER_MM)
    corners = _detect_macro_corners_arclength(pts, corner_deg=corner_deg, window_pt=window_pt)
    c0 = corners[0]
    p_start = np.round(pts[c0], 2)
    out = [f"M {p_start[0]:.2f} {p_start[1]:.2f}"]
    n_c = 0
    n_l = 0
    all_fitted_segs_rounded = []
    cur_pt = p_start.copy()

    smooth_budget = min(0.18, max_err_pt * 0.45) if presmooth_raster else 0.0
    fit_tol = max(0.08, max_err_pt - smooth_budget) if presmooth_raster else max_err_pt

    for ci in range(len(corners)):
        a = corners[ci]
        b = corners[(ci + 1) % len(corners)]
        if b > a:
            raw_chain = pts[a:b + 1]
        elif b < a:
            raw_chain = np.vstack([pts[a:], pts[:b + 1]])
        else:
            raw_chain = np.vstack([pts[a:], pts[:a + 1]])

        if presmooth_raster and len(raw_chain) >= 6:
            med_step = float(np.median(np.linalg.norm(np.diff(raw_chain, axis=0), axis=1)))
            if med_step <= 1.4:
                chain = _bounded_smooth_chain(raw_chain, max_disp_pt=smooth_budget, n_iters=3)
                eff_tol = fit_tol
            else:
                chain = raw_chain
                eff_tol = max_err_pt
        else:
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
                p_end = np.round(seg[2], 2)
                out.append(f"L {p_end[0]:.2f} {p_end[1]:.2f}")
                n_l += 1
                if verify_hausdorff:
                    all_fitted_segs_rounded.append(("L", cur_pt.copy(), p_end.copy()))
                cur_pt = p_end
            else:
                p1r, p2r, p3r = np.round(seg[2], 2), np.round(seg[3], 2), np.round(seg[4], 2)
                out.append(f"C {p1r[0]:.2f} {p1r[1]:.2f} {p2r[0]:.2f} {p2r[1]:.2f} {p3r[0]:.2f} {p3r[1]:.2f}")
                n_c += 1
                if verify_hausdorff:
                    all_fitted_segs_rounded.append(("C", cur_pt.copy(), p1r.copy(), p2r.copy(), p3r.copy()))
                cur_pt = p3r

    out.append("Z")
    max_h = 0.0
    if verify_hausdorff and all_fitted_segs_rounded:
        raw_closed = np.vstack([pts[c0:], pts[:c0 + 1]])
        p_fit_dense = _sample_fitted_segs_dense(p_start, all_fitted_segs_rounded, step_pt=0.45)
        max_h = compute_bidirectional_hausdorff_pt(raw_closed, p_fit_dense)
    return " ".join(out), n_c + n_l, n_c, n_l, max_h


def orient_geom_opposite_winding(geom):
    if geom is None or geom.is_empty:
        return MultiPolygon([])
    if isinstance(geom, Polygon):
        return orient(geom, sign=1.0)
    polys = [orient(g, sign=1.0) for g in geom.geoms if isinstance(g, Polygon) and not g.is_empty]
    if not polys:
        return MultiPolygon([])
    return polys[0] if len(polys) == 1 else MultiPolygon(polys)


def verify_opposite_winding(geom):
    if geom is None or geom.is_empty:
        return True
    polys = [geom] if isinstance(geom, Polygon) else [g for g in geom.geoms if isinstance(g, Polygon)]
    for p in polys:
        if p.is_empty:
            continue
        if not p.exterior.is_ccw:
            return False
        for h in p.interiors:
            if h.is_ccw:
                return False
    return True


def mask_to_shapely_pt_v2(mask_bool, px_per_mm, min_area_mm2=2.0, simplify_mm=0.0):
    u8 = (mask_bool.astype(np.uint8) * 255)
    pad = np.pad(u8, 1, mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return MultiPolygon([])
    hier = hierarchy[0]
    pt_per_px = PT_PER_MM / px_per_mm
    min_area_pt2 = min_area_mm2 * (PT_PER_MM ** 2)
    polys = []
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue
        pts = (cnt[:, 0, :].astype(float) - 1.0) * pt_per_px
        if len(pts) < 3:
            continue
        holes = []
        child = hier[idx][2]
        while child != -1:
            hpts = (contours[child][:, 0, :].astype(float) - 1.0) * pt_per_px
            if len(hpts) >= 3:
                try:
                    hp = Polygon(hpts)
                    if hp.area >= min_area_pt2 * 0.4:
                        holes.append(hpts)
                except Exception:
                    pass
            child = hier[child][0]
        try:
            p = Polygon(pts, holes)
            if not p.is_valid:
                p = p.buffer(0)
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


def geom_to_opposite_winding_spline_d_v2(geom, max_err_pt=0.35, presmooth_raster=True, verify_hausdorff=True):
    if geom is None or geom.is_empty:
        return "", 0, 0, 0, 0, 0.0
    geom_o = orient_geom_opposite_winding(geom)
    polys = [geom_o] if isinstance(geom_o, Polygon) else [g for g in geom_o.geoms if isinstance(g, Polygon)]
    parts = []
    n_sub = n_cmds = n_c_tot = n_l_tot = 0
    worst_h = 0.0
    for p in polys:
        if p.is_empty or p.area < 0.25:
            continue
        d_ext, c_tot, nc, nl, h_e = fit_ring_to_spline_d_v2(
            list(p.exterior.coords), max_err_pt=max_err_pt,
            presmooth_raster=presmooth_raster, verify_hausdorff=verify_hausdorff,
        )
        if d_ext:
            parts.append(d_ext)
            n_sub += 1; n_cmds += c_tot; n_c_tot += nc; n_l_tot += nl; worst_h = max(worst_h, h_e)
        for interior in p.interiors:
            d_int, ci_tot, nci, nli, h_i = fit_ring_to_spline_d_v2(
                list(interior.coords), max_err_pt=max_err_pt,
                presmooth_raster=presmooth_raster, verify_hausdorff=verify_hausdorff,
            )
            if d_int:
                parts.append(d_int)
                n_sub += 1; n_cmds += ci_tot; n_c_tot += nci; n_l_tot += nli; worst_h = max(worst_h, h_i)
    return " ".join(parts), n_sub, n_cmds, n_c_tot, n_l_tot, worst_h


# ===========================================================================
# 2. MORPHOLOGICAL, SUB-KERF PRUNING, LOCAL SKELETON NECK REPAIR & BACKING
# ===========================================================================
def _zhang_suen_thinning(bin_mask, max_iters=120):
    img = bin_mask.astype(np.uint8).copy()
    if not np.any(img):
        return img.astype(bool)
    p = np.pad(img, 1, mode="constant", constant_values=0)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = p[:-2, 1:-1]; p3 = p[:-2, 2:]; p4 = p[1:-1, 2:]
            p5 = p[2:, 2:];    p6 = p[2:, 1:-1]; p7 = p[2:, :-2]
            p8 = p[1:-1, :-2]; p9 = p[:-2, :-2]; center = p[1:-1, 1:-1]
            B = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            A = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
            else:
                cond = (center == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
            if np.any(cond):
                p[1:-1, 1:-1][cond] = 0
                changed = True
        if not changed:
            break
    return p[1:-1, 1:-1].astype(bool)


def audit_local_skeleton_strut_width(mask_bool, px_per_mm, min_strut_mm=0.80):
    """
    R13 NEW DRC: Measure local skeleton width (2 * EDT) along the medial axis so
    sub-kerf pinched necks (< 0.80 mm) inside large 1-piece lattices (T7, T2a, T2b)
    are detected rather than masked by component max-width!
    """
    m = mask_bool.astype(bool)
    if not np.any(m):
        return {
            "skel_px": 0, "skel_interior_px": 0,
            "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "min_all_strut_mm": None, "min_interior_strut_mm": None,
        }
    edt_mm = ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1] / px_per_mm
    # Any strut <= 4.5 mm wide finishes thinning in <= 12 Zhang-Suen iterations;
    # thick slabs > 4.5 mm retain deg >= 5 inside and are excluded from 1-px skeleton check (all >> 0.80 mm!).
    max_it = max(10, int(math.ceil(2.5 * px_per_mm)) + 2)
    skel_raw = _zhang_suen_thinning(m, max_iters=max_it)
    if not np.any(skel_raw):
        return {
            "skel_px": 0, "skel_interior_px": 0,
            "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "min_all_strut_mm": None, "min_interior_strut_mm": None,
        }
    s_u8_raw = skel_raw.astype(np.uint8)
    ps_raw = np.pad(s_u8_raw, 1, mode="constant", constant_values=0)
    deg_raw = (
        ps_raw[:-2, :-2] + ps_raw[:-2, 1:-1] + ps_raw[:-2, 2:]
        + ps_raw[1:-1, :-2] + ps_raw[1:-1, 2:]
        + ps_raw[2:, :-2] + ps_raw[2:, 1:-1] + ps_raw[2:, 2:]
    ) * s_u8_raw
    # Keep true 1-px thinned skeleton pixels (exclude un-thinned thick slab interiors where 2*edt >> 2.0mm and deg >= 5)
    skel = skel_raw & ((deg_raw <= 4) | (2.0 * edt_mm < 1.5))
    if not np.any(skel):
        # Entire mask is a massive solid slab with zero thin struts!
        return {
            "skel_px": 1, "skel_interior_px": 1,
            "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0,
            "min_all_strut_mm": round(2.0 * float(edt_mm[m].max()), 3),
            "min_interior_strut_mm": round(2.0 * float(edt_mm[m].max()), 3),
        }
    s_u8 = skel.astype(np.uint8)
    ps = np.pad(s_u8, 1, mode="constant", constant_values=0)
    deg = (
        ps[:-2, :-2] + ps[:-2, 1:-1] + ps[:-2, 2:]
        + ps[1:-1, :-2] + ps[1:-1, 2:]
        + ps[2:, :-2] + ps[2:, 1:-1] + ps[2:, 2:]
    ) * s_u8
    # Structural interior skeleton = pixels with degree >= 2 (excludes 1-px tapered tip endpoints)
    # Also exclude 1-px neighbors directly touching a tip endpoint (tip taper zone <= 0.5mm)
    tips = skel & (deg <= 1)
    tip_zone = cv2.dilate(tips.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    skel_int = skel & (deg >= 2) & ~tip_zone

    w_all = 2.0 * edt_mm[skel]
    sub_all = int((w_all < min_strut_mm).sum())
    n_all = int(skel.sum())

    if np.any(skel_int):
        w_int = 2.0 * edt_mm[skel_int]
        sub_int = int((w_int < min_strut_mm).sum())
        n_int = int(skel_int.sum())
        min_int = round(float(w_int.min()), 3)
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
        "min_all_strut_mm": round(float(w_all.min()), 3),
        "min_interior_strut_mm": min_int,
    }


def repair_local_skeleton_necks(mask_bool, px_per_mm, target_min_mm=0.92, clip_mask=None, max_iters=3):
    """
    R13 TARGETED LOCAL NECK THICKENING:
    Dilates ONLY sub-kerf medial-axis necks (2 * EDT < target_min_mm) to >= target_min_mm,
    leaving wide regions & stained-glass panes completely un-bloated!
    """
    m = mask_bool.astype(bool).copy()
    if not np.any(m):
        return m
    r_fix = max(1, int(math.ceil(0.50 * target_min_mm * px_per_mm)))
    k_fix = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fix + 1, 2 * r_fix + 1))
    max_it = max(8, int(math.ceil(1.8 * px_per_mm)) + 2)
    for _ in range(max_iters):
        edt_mm = ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1] / px_per_mm
        skel = _zhang_suen_thinning(m, max_iters=max_it)
        if not np.any(skel):
            break
        thin_skel = skel & (2.0 * edt_mm < target_min_mm)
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


def prune_sub_kerf_components(mask_bool, px_per_mm, min_area_mm2=2.8, min_width_mm=0.88):
    m = mask_bool.astype(bool)
    if not np.any(m):
        return m
    edt_mm = ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1] / px_per_mm
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    min_px = int(math.ceil(min_area_mm2 * (px_per_mm ** 2)))
    out = np.zeros_like(m, dtype=bool)
    for lid in range(1, num_l):
        if int(stats[lid, cv2.CC_STAT_AREA]) < min_px:
            continue
        cm = (labels == lid)
        if 2.0 * float(edt_mm[cm].max()) >= min_width_mm:
            out |= cm
    return out


def clean_cuttable_mask(mask_bool, px_per_mm, min_feature_mm=1.2, min_area_mm2=6.0, close_first=True):
    m = mask_bool.astype(np.uint8)
    r_open = max(1, int(round(0.45 * min_feature_mm * px_per_mm)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
    if close_first:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    return prune_sub_kerf_components(
        m.astype(bool), px_per_mm,
        min_area_mm2=max(2.8, min_area_mm2),
        min_width_mm=max(0.88, min_feature_mm * 0.72),
    )


def apply_vectorloom_hidden_backing(layer_masks_back_to_front, px_per_mm, hide_inset_mm=1.4, make_base_solid=True):
    L = len(layer_masks_back_to_front)
    H, W = layer_masks_back_to_front[0].shape
    out = [m.copy().astype(bool) for m in layer_masks_back_to_front]
    if make_base_solid:
        u_all = np.zeros((H, W), dtype=bool)
        for m in out:
            u_all |= m
        out[0] = u_all
    r_hide = max(1, int(round(hide_inset_mm * px_per_mm)))
    k_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_hide + 1, 2 * r_hide + 1))
    upper_union = np.zeros((H, W), dtype=bool)
    for i in range(L - 1, 0, -1):
        if np.any(upper_union):
            hidden_support = cv2.erode(upper_union.astype(np.uint8), k_erode).astype(bool)
            hidden_support = prune_sub_kerf_components(hidden_support, px_per_mm, min_area_mm2=3.2, min_width_mm=0.95)
            out[i] = out[i] | hidden_support
        out[i] = prune_sub_kerf_components(out[i], px_per_mm, min_area_mm2=2.8, min_width_mm=0.88)
        upper_union = upper_union | out[i]
    return out


# ===========================================================================
# 3. TRUE PHYSICAL Z-PLANE STAGE-4 HARD-GATE CERTIFIER v4 (ZERO LOOPHOLES!)
#    - Replaces global cumulative_support_mode=True with True Physical Z-Plane
#      Support Tracking (resets cur_z_plane_mask to m_full after every
#      FOAM_TAPE / SHAKER_WALL_2X elevation step -> 0 px foam over air!)
#    - Reconstructs foam_full_mask STRICTLY from emitted placements_px ONLY
#      (zero phantom unreported vertex cap_b discs!)
#    - Local Skeleton Minimum Strut-Width DRC (interior necks 2*EDT >= 0.80mm)
#    - FOLD_TAB_GLUE certification (total_pieces == 1, L+R edge contact,
#      n_pleats == n_panels, gusset_height == panel_height)
#    - T2a/T2b Open-Work Exposed Cutout-Window Visibility DRC (>= 50%!)
# ===========================================================================
def _extract_skeleton_straight_strips(safe_min_mask, edt_ov_mm, r_margin_mm, ppm_ds, min_len_mm=6.0, max_len_mm=50.0):
    H, W = safe_min_mask.shape
    skel = _zhang_suen_thinning(safe_min_mask)
    if not np.any(skel):
        return []

    s_u8 = skel.astype(np.uint8)
    ps = np.pad(s_u8, 1, mode="constant", constant_values=0)
    nbr_count = (
        ps[:-2, :-2] + ps[:-2, 1:-1] + ps[:-2, 2:]
        + ps[1:-1, :-2] + ps[1:-1, 2:]
        + ps[2:, :-2] + ps[2:, 1:-1] + ps[2:, 2:]
    )
    deg = nbr_count * s_u8
    branch_mask = skel & ~(deg >= 3)

    n_cc, lbl = cv2.connectedComponents(branch_mask.astype(np.uint8), connectivity=8)
    chains = []
    nbrs8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    for cid in range(1, n_cc):
        ys, xs = np.where(lbl == cid)
        if len(ys) < max(3, int(round(min_len_mm * ppm_ds * 0.7))):
            continue
        pts_sorted = sorted(zip(ys.tolist(), xs.tolist()))
        pts_set = set(pts_sorted)
        start = None
        for pt in pts_sorted:
            cnt = sum(1 for dy, dx in nbrs8 if (pt[0] + dy, pt[1] + dx) in pts_set)
            if cnt <= 1:
                start = pt
                break
        if start is None:
            start = pts_sorted[0]
        ordered = [start]
        visited = {start}
        cur = start
        while True:
            nxt = None
            for dy, dx in nbrs8:
                cand = (cur[0] + dy, cur[1] + dx)
                if cand in pts_set and cand not in visited:
                    nxt = cand
                    break
            if nxt is None:
                break
            ordered.append(nxt)
            visited.add(nxt)
            cur = nxt
        if len(ordered) >= 4:
            chains.append(np.array([(x, y) for (y, x) in ordered], dtype=float))

    candidates = []
    roll_widths = [12.7, 6.35, 3.18]
    safety_buf = 0.18

    for ch in chains:
        approx = cv2.approxPolyDP(ch.astype(np.float32).reshape(-1, 1, 2), max(1.0, 0.55 * ppm_ds), False).reshape(-1, 2)
        for k in range(len(approx) - 1):
            p0 = approx[k].astype(float)
            p1 = approx[k + 1].astype(float)
            seg_len_mm = float(np.linalg.norm(p1 - p0)) / ppm_ds
            if seg_len_mm < min_len_mm:
                continue
            n_sub = max(1, int(math.ceil(seg_len_mm / max_len_mm)))
            for si in range(n_sub):
                a = p0 + (si / n_sub) * (p1 - p0)
                b = p0 + ((si + 1) / n_sub) * (p1 - p0)
                sub_len_mm = float(np.linalg.norm(b - a)) / ppm_ds
                if sub_len_mm < min_len_mm:
                    continue
                n_s = max(6, int(math.ceil(sub_len_mm * ppm_ds * 1.5)))
                ts = np.linspace(0.0, 1.0, n_s)
                xs = np.clip(np.round(a[0] + ts * (b[0] - a[0])).astype(int), 0, W - 1)
                ys = np.clip(np.round(a[1] + ts * (b[1] - a[1])).astype(int), 0, H - 1)
                min_edt = float(edt_ov_mm[ys, xs].min())
                chosen_w = None
                for rw in roll_widths:
                    if min_edt >= (r_margin_mm + rw / 2.0 + safety_buf):
                        chosen_w = rw
                        break
                if chosen_w is not None:
                    candidates.append({
                        "p0_ds": a, "p1_ds": b,
                        "len_mm": sub_len_mm, "width_mm": chosen_w, "min_edt_mm": min_edt,
                        "pts_yx": sorted(set(zip(ys.tolist(), xs.tolist()))),
                    })
    candidates.sort(key=lambda c: (round(c["len_mm"] * c["width_mm"], 4), round(c["p0_ds"][0], 2), round(c["p0_ds"][1], 2)), reverse=True)
    return candidates


def _geodesic_bfs_dist_mm(mask_bool, seed_pts_yx, px_per_mm):
    H, W = mask_bool.shape
    dist = np.full((H, W), np.inf, dtype=np.float32)
    in_q = np.zeros((H, W), dtype=bool)
    q = deque()
    for (y, x) in seed_pts_yx:
        if 0 <= y < H and 0 <= x < W and mask_bool[y, x] and dist[y, x] > 0.0:
            dist[y, x] = 0.0
            q.append((y, x))
            in_q[y, x] = True
    if not q:
        return dist
    inv_ppm = float(1.0 / px_per_mm)
    diag = float(math.sqrt(2.0) * inv_ppm)
    nbrs = [
        (-1, 0, inv_ppm), (1, 0, inv_ppm), (0, -1, inv_ppm), (0, 1, inv_ppm),
        (-1, -1, diag), (-1, 1, diag), (1, -1, diag), (1, 1, diag),
    ]
    while q:
        y, x = q.popleft()
        in_q[y, x] = False
        d0 = float(dist[y, x])
        for dy, dx, step in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and mask_bool[ny, nx]:
                nd = d0 + step
                if nd < dist[ny, nx]:
                    dist[ny, nx] = nd
                    if not in_q[ny, nx]:
                        q.append((ny, nx))
                        in_q[ny, nx] = True
    return dist


def _rasterize_strip_mask(H, W, p0_xy, p1_xy, width_px, end_extend_px=0.0):
    v = p1_xy - p0_xy
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return np.zeros((H, W), dtype=bool)
    u = v / L
    p0e = p0_xy - u * end_extend_px
    p1e = p1_xy + u * end_extend_px
    n = np.array([-u[1], u[0]]) * (width_px * 0.5)
    corners = np.round(np.array([p0e + n, p1e + n, p1e - n, p0e - n])).astype(np.int32)
    m = np.zeros((H, W), dtype=np.uint8)
    cv2.fillConvexPoly(m, corners, 1)
    return m.astype(bool)


def rasterize_placements_strictly(H, W, placements_px, px_per_mm):
    """
    R13 ZERO-PHANTOM VERIFIER:
    Reconstruct the exact placed foam bitmap STRICTLY from emitted placements_px ONLY
    (rectangles and dots). No hidden cap_b discs can ever exist!
    """
    m = np.zeros((H, W), dtype=bool)
    for pl in placements_px:
        if pl["type"] in ("strip", "shaker_wall_strip"):
            p0 = np.array([pl["x0"], pl["y0"]], dtype=float)
            p1 = np.array([pl["x1"], pl["y1"]], dtype=float)
            m |= _rasterize_strip_mask(H, W, p0, p1, pl["width_mm"] * px_per_mm, end_extend_px=0.0)
        elif pl["type"] == "dot":
            dm = np.zeros((H, W), dtype=np.uint8)
            cv2.circle(dm, (int(round(pl["x"])), int(round(pl["y"]))), int(pl["r_px"]), 1, -1)
            m |= dm.astype(bool)
    return m


def _flood_fill_enclosed_cavity(barrier_mask_bool):
    H, W = barrier_mask_bool.shape
    inv = (~barrier_mask_bool).astype(np.uint8)
    ext = inv.copy()
    ff_m = np.zeros((H + 2, W + 2), np.uint8)
    for bx in range(W):
        if ext[0, bx] == 1:
            cv2.floodFill(ext, ff_m, (bx, 0), 2)
        if ext[H - 1, bx] == 1:
            cv2.floodFill(ext, ff_m, (bx, H - 1), 2)
    for by in range(H):
        if ext[by, 0] == 1:
            cv2.floodFill(ext, ff_m, (0, by), 2)
        if ext[by, W - 1] == 1:
            cv2.floodFill(ext, ff_m, (W - 1, by), 2)
    return (ext == 1)


def _extract_watertight_shaker_loop_strips(edt_ov_full_mm, r_margin_2x_mm, px_per_mm, strip_w_mm=3.18):
    """
    R13 FIX: ZERO phantom unreported vertex cap_b discs!
    Build a CLOSED, MITERED-OVERLAP polygon of straight 3.18 mm double-foam strips,
    verify watertightness STRICTLY on rasterize_placements_strictly(strips) alone!
    """
    H, W = edt_ov_full_mm.shape
    half_w_mm = strip_w_mm * 0.5
    safe_center = edt_ov_full_mm >= (r_margin_2x_mm + half_w_mm + 0.12)
    cav_all = _flood_fill_enclosed_cavity(safe_center)
    if not np.any(cav_all):
        return [], np.zeros((H, W), dtype=bool)
    nc, lbl, stats, _ = cv2.connectedComponentsWithStats(cav_all.astype(np.uint8), connectivity=8)
    if nc <= 1:
        return [], np.zeros((H, W), dtype=bool)
    best_c = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cav_main = (lbl == best_c)

    dist_from_cav_mm = ndimage.distance_transform_edt(~cav_main) / px_per_mm
    ring_band = safe_center & (dist_from_cav_mm <= max(0.65, 1.8 / px_per_mm))
    loop_interior = ndimage.binary_fill_holes(cav_main | ring_band)
    cnts, _ = cv2.findContours(loop_interior.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return [], np.zeros((H, W), dtype=bool)
    cnt = max(cnts, key=cv2.contourArea)

    w_px = strip_w_mm * px_per_mm
    ext_px = half_w_mm * 1.05 * px_per_mm
    for eps_mm in (0.75, 0.45, 0.28, 0.16):
        approx = cv2.approxPolyDP(cnt.astype(np.float32), max(0.8, eps_mm * px_per_mm), True).reshape(-1, 2).astype(float)
        if len(approx) < 4:
            continue
        verts = []
        M = len(approx)
        for k in range(M):
            p0 = approx[k]
            p1 = approx[(k + 1) % M]
            L_mm = float(np.linalg.norm(p1 - p0)) / px_per_mm
            n_sub = max(1, int(math.ceil(L_mm / 36.0)))
            for s in range(n_sub):
                verts.append(p0 + (s / n_sub) * (p1 - p0))
        verts = np.asarray(verts, dtype=float)

        strips = []
        bleed_found = False
        MV = len(verts)
        for k in range(MV):
            p0 = verts[k]
            p1 = verts[(k + 1) % MV]
            L_mm = float(np.linalg.norm(p1 - p0)) / px_per_mm
            if L_mm < 1.2:
                continue
            chosen_ext = None
            for frac in (0.95, 0.75, 0.55, 0.35, 0.18, 0.0):
                sm = _rasterize_strip_mask(H, W, p0, p1, w_px, end_extend_px=ext_px * frac)
                if np.any(sm) and float(edt_ov_full_mm[sm].min()) >= r_margin_2x_mm:
                    chosen_ext = (ext_px * frac) / px_per_mm
                    break
            if chosen_ext is None:
                bleed_found = True
                break
            u = _unit(p1 - p0)
            p0e = p0 - u * (chosen_ext * px_per_mm)
            p1e = p1 + u * (chosen_ext * px_per_mm)
            strips.append({
                "type": "shaker_wall_strip",
                "x0": float(p0e[0]), "y0": float(p0e[1]),
                "x1": float(p1e[0]), "y1": float(p1e[1]),
                "width_mm": strip_w_mm,
                "len_mm": round(L_mm + 2.0 * chosen_ext, 1),
            })
        if not bleed_found and strips:
            # STRICT VERIFICATION: Rasterize ONLY emitted rectangular strips (ZERO cap_b discs!)
            emitted_mask = rasterize_placements_strictly(H, W, strips, px_per_mm)
            sealed_cav = _flood_fill_enclosed_cavity(emitted_mask)
            if float(sealed_cav.sum()) / (px_per_mm ** 2) >= 200.0:
                if float(edt_ov_full_mm[emitted_mask].min()) >= r_margin_2x_mm - 0.02:
                    return strips, emitted_mask

    return [], np.zeros((H, W), dtype=bool)


def audit_openwork_cutout_visibility(layer_masks, bondings):
    """
    R13 OPEN-WORK DRC FOR T2a / T2b:
    For each FOAM_TAPE tier k, compute its interior cutout windows (binary_fill_holes(M_k) & ~M_k)
    and measure what % of those cutout pixels remain genuinely visible and NON-OCCLUDED
    in the final top-down assembled stack (NOT blanketed by higher solid core_discs!).
    """
    L = len(layer_masks)
    H, W = layer_masks[0].shape
    reports = []
    for k in range(1, L):
        if bondings[k] != "FOAM_TAPE":
            continue
        mk = layer_masks[k].astype(bool)
        filled = ndimage.binary_fill_holes(mk)
        # Also include silhouette-level open indentations relative to L0 base!
        l0 = layer_masks[0].astype(bool)
        # True interior cutout windows carved inside tier k's filled envelope
        int_windows = filled & ~mk
        # Total negative-space reveal relative to L0 (both interior holes + stepped open filigree!)
        reveal_vs_l0 = l0 & ~mk
        upper_union = np.zeros((H, W), dtype=bool)
        for j in range(k + 1, L):
            upper_union |= layer_masks[j].astype(bool)
        # Exposed non-occluded interior cutout windows of tier k
        win_px = int(int_windows.sum())
        exp_win_px = int((int_windows & ~upper_union).sum())
        vis_pct = round(100.0 * exp_win_px / max(win_px, 1), 1) if win_px > 0 else 0.0
        # Own color visible fraction (pixels of mk not covered by higher layers)
        own_vis_px = int((mk & ~upper_union).sum())
        own_vis_pct = round(100.0 * own_vis_px / max(int(mk.sum()), 1), 1)
        win_area_pct = round(100.0 * win_px / max(int(filled.sum()), 1), 1)
        rev_area_pct = round(100.0 * int(reveal_vs_l0.sum()) / max(int(l0.sum()), 1), 1)
        reports.append({
            "layer_idx": k,
            "interior_window_area_pct": win_area_pct,
            "reveal_vs_base_pct": rev_area_pct,
            "exposed_cutout_vis_pct": vis_pct,
            "own_color_exposed_pct": own_vis_pct,
            "pass_openwork": (win_area_pct >= 4.0 and vis_pct >= 50.0 and own_vis_pct >= 8.0),
        })
    return reports


def certify_stack_geodesic_foam_v4(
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
    max_skel_sub_kerf_pct=1.5,
    ds_factor=2,
    custom_shaker_foam_mask=None,
):
    """
    TRUE PHYSICAL Z-PLANE Stage-4 Hard-Gate Certifier v4 (Zero Loopholes):
    1. True Physical Z-Plane Support Tracking:
       - Tracks cur_z_plane_mask (resets strictly to m_full after every FOAM_TAPE or
         SHAKER_WALL_2X elevation jump!).
       - Enforces 0 px foam_over_air AND 0 px true Z-plane parallax bleed!
       - Properly distinguishes ApertureHero (FLAT_GLUE on L00 before foam) from
         FgHeroAccent (FLAT_GLUE on elevated stage S_k).
    2. Strict Emitted-Placement Verification:
       - Reconstructs foam mask ONLY from emitted placements_px (no phantom cap_b discs!).
    3. Local Skeleton Minimum Strut-Width DRC (skel 2*EDT >= 0.80 mm on interior necks).
    4. FOLD_TAB_GLUE Certification (total_pieces == 1, L+R edge contact, n_pleats == n_panels,
       gusset_height == panel_height).
    5. T2a/T2b Open-Work Exposed Cutout-Window Visibility DRC (>= 50% exposed!).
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
        max_tot_pcs_lim = 115 if topo_u.startswith("T3") else 85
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

    ppm_ds = px_per_mm / ds_factor
    layer_reports = []
    cum_height_mm = paper_thick_mm

    # TRUE PHYSICAL Z-PLANE SUPPORT STATE!
    cur_z_plane_idx = 0
    cur_z_plane_mask = layer_masks_back_to_front[0].astype(bool).copy()

    def _audit_pieces(m_bool, sup_bool, check_support=True, min_ov_frac=0.55):
        num_cc, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(m_bool.astype(np.uint8), connectivity=8)
        over_solid = 0
        over_void = 0
        pa = {
            "total_pieces": max(0, num_cc - 1),
            "foam_capable_pieces": 0,
            "flat_glue_req_pieces": 0,
            "sub_kerf_fail_pieces": 0,
            "min_piece_area_mm2": None,
            "min_piece_width_mm": None,
        }
        edt_self = ndimage.distance_transform_edt(np.pad(m_bool, 1, constant_values=False))[1:-1, 1:-1] / px_per_mm
        min_a, min_w = 1e9, 1e9
        for cid in range(1, num_cc):
            cm = (labels_cc == cid)
            area_px = int(stats_cc[cid, cv2.CC_STAT_AREA])
            area_mm2 = area_px / (px_per_mm ** 2)
            max_w_mm = 2.0 * float(edt_self[cm].max())
            min_a = min(min_a, area_mm2)
            min_w = min(min_w, max_w_mm)
            if check_support:
                ov_frac = float((cm & sup_bool).sum()) / max(area_px, 1)
                if ov_frac >= min_ov_frac:
                    if num_cc > 2:
                        over_solid += 1
                else:
                    over_void += 1
            if area_mm2 < 2.5 or max_w_mm < 0.80:
                pa["sub_kerf_fail_pieces"] += 1
            elif max_w_mm >= 2.0 * (req_dot_clear_mm + 0.15):
                pa["foam_capable_pieces"] += 1
            else:
                pa["flat_glue_req_pieces"] += 1
        if pa["total_pieces"] > 0:
            pa["min_piece_area_mm2"] = round(min_a, 2)
            pa["min_piece_width_mm"] = round(min_w, 2)
        return pa, over_solid, over_void

    for i in range(L):
        m_full = layer_masks_back_to_front[i].astype(bool)
        H, W = m_full.shape
        if i == 0:
            pa0, _, _ = _audit_pieces(m_full, m_full, check_support=False)
            sk0 = audit_local_skeleton_strut_width(m_full, px_per_mm)
            fail0 = []
            if pa0["sub_kerf_fail_pieces"] > 0:
                fail0.append(f"sub_kerf_pieces={pa0['sub_kerf_fail_pieces']}")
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
                "shaker_watertight": None, "shaker_placed_foam_watertight": None, "shaker_cavity_mm2": None,
                "fold_panel_touches_lr": None,
                "piece_audit": pa0, "skel_strut_audit": sk0,
                "safe_foam_area_pct": 100.0, "pass": len(fail0) == 0, "fail_reasons": fail0,
            })
            continue

        # TRUE PHYSICAL Z-PLANE SUPPORT (strictly the immediately underlying physical Z-plane!)
        sup_full = cur_z_plane_mask.copy()

        fmode = forced_modes[i]
        auto_mode = (fmode is None)
        # Preliminary piece audit using appropriate physical support semantics
        if fmode == "FOLD_TAB_GLUE":
            piece_audit, over_solid, over_void = _audit_pieces(m_full, sup_full, check_support=False)
        elif fmode == "ACETATE_GLUE":
            piece_audit, over_solid, over_void = _audit_pieces(m_full, sup_full, check_support=True, min_ov_frac=0.18)
        else:
            piece_audit, over_solid, over_void = _audit_pieces(m_full, sup_full, check_support=True, min_ov_frac=0.55)

        skel_audit = audit_local_skeleton_strut_width(m_full, px_per_mm) if fmode != "ACETATE_GLUE" else {
            "skel_px": 0, "skel_interior_px": 0, "sub_kerf_all_px": 0, "sub_kerf_all_pct": 0.0,
            "sub_kerf_interior_px": 0, "sub_kerf_interior_pct": 0.0, "min_all_strut_mm": None, "min_interior_strut_mm": None,
        }

        h_ds, w_ds = max(32, H // ds_factor), max(32, W // ds_factor)
        m_ds = cv2.resize(m_full.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
        sup_ds = cv2.resize(sup_full.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
        ov_ds = m_ds & sup_ds
        ov_full = m_full & sup_full

        edt_ov_ds_mm = ndimage.distance_transform_edt(np.pad(ov_ds, 1, constant_values=False))[1:-1, 1:-1] / ppm_ds
        edt_ov_full_mm = ndimage.distance_transform_edt(np.pad(ov_full, 1, constant_values=False))[1:-1, 1:-1] / px_per_mm

        safe_strip_min = edt_ov_ds_mm >= (req_strip_min_clear_mm + 0.18)
        safe_dot = edt_ov_ds_mm >= (req_dot_clear_mm + 0.18)
        area_m_ds = max(int(m_ds.sum()), 1)
        safe_foam_pct = 100.0 * float(safe_dot.sum()) / area_m_ds

        if fmode in ("FLAT_GLUE", "ACETATE_GLUE", "SHAKER_WALL_2X", "FOLD_TAB_GLUE", "FOAM_TAPE"):
            bonding = fmode
        else:
            projected_h = cum_height_mm + paper_thick_mm + foam_thick_mm
            if safe_foam_pct < 6.0 or projected_h > max_stack_mm or (over_solid >= 4 and safe_foam_pct < 20.0):
                bonding = "FLAT_GLUE"
            else:
                bonding = "FOAM_TAPE"

        placements_px = []
        n_strips = 0
        n_dots = 0
        foam_over_air_px = 0
        indep_bleed_px = 0
        min_clear_obs = None
        max_geo_mm = 0.0
        p98_geo_mm = 0.0
        unreachable_px = 0
        unreachable_pct = 0.0
        shaker_watertight = None
        shaker_placed_wt = None
        shaker_cavity_mm2 = None
        fold_panel_touches_lr = None
        auto_demoted_reason = None

        if bonding == "SHAKER_WALL_2X":
            if custom_shaker_foam_mask is not None:
                emitted_foam_mask = custom_shaker_foam_mask.astype(bool)
                loop_strips = []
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

            # STRICT POST-EMISSION VERIFICATION ON EMITTED PLACEMENTS ONLY!
            enclosed_placed = _flood_fill_enclosed_cavity(emitted_foam_mask)
            shaker_cavity_mm2 = round(float(enclosed_placed.sum()) / (px_per_mm ** 2), 1)
            shaker_placed_wt = (shaker_cavity_mm2 >= 200.0)
            shaker_watertight = shaker_placed_wt

            if np.any(emitted_foam_mask):
                foam_over_air_px = int((emitted_foam_mask & ~sup_full).sum())
                min_clear_obs = round(float(edt_ov_full_mm[emitted_foam_mask].min()), 3)
                indep_bleed_px = int((emitted_foam_mask & (edt_ov_full_mm < r_margin_2x_mm - 0.02)).sum())
            else:
                foam_over_air_px = 0
                min_clear_obs = None
                indep_bleed_px = 0

            if seeds:
                gdist = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
                fin = m_ds & np.isfinite(gdist)
                unreachable_px = int((m_ds & ~np.isfinite(gdist)).sum())
                unreachable_pct = round(100.0 * unreachable_px / area_m_ds, 2)
                max_geo_mm = float(gdist[fin].max()) if np.any(fin) else 999.0
                p98_geo_mm = float(np.percentile(gdist[fin], 98)) if np.any(fin) else 999.0
            else:
                unreachable_px = int(m_ds.sum())
                unreachable_pct = 100.0
                max_geo_mm = 999.0
                p98_geo_mm = 999.0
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
                    best_idx = -1
                    best_score = -1.0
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
                            best_score = score
                            best_idx = idx_c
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
                                ok_w = rw
                                sm_f = sm_try
                                break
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

            # STRICT POST-EMISSION VERIFICATION ON EMITTED PLACEMENTS ONLY!
            emitted_foam_mask = rasterize_placements_strictly(H, W, placements_px, px_per_mm)
            if seeds:
                gdist_final = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
                fin = m_ds & np.isfinite(gdist_final)
                unreachable_px = int((m_ds & ~np.isfinite(gdist_final)).sum())
                unreachable_pct = round(100.0 * unreachable_px / area_m_ds, 2)
                max_geo_mm = float(gdist_final[fin].max()) if np.any(fin) else 999.0
                p98_geo_mm = float(np.percentile(gdist_final[fin], 98)) if np.any(fin) else 999.0
            else:
                unreachable_px = int(m_ds.sum())
                unreachable_pct = 100.0
                max_geo_mm = 999.0
                p98_geo_mm = 999.0

            if np.any(emitted_foam_mask):
                foam_over_air_px = int((emitted_foam_mask & ~sup_full).sum())
                min_clear_obs = round(float(edt_ov_full_mm[emitted_foam_mask].min()), 3)
                indep_bleed_px = int((emitted_foam_mask & (edt_ov_full_mm < r_margin_mm - 0.02)).sum())
            else:
                foam_over_air_px = 0
                min_clear_obs = None
                indep_bleed_px = 0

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
            # Verify panel touches BOTH left and right fold margins
            margin_px = max(2, int(round(3.0 * px_per_mm)))
            touches_l = bool(np.any(m_full[:, :margin_px]))
            touches_r = bool(np.any(m_full[:, -margin_px:]))
            fold_panel_touches_lr = (touches_l and touches_r)
            z_lift = 0.0
            cum_height_mm += paper_thick_mm
        else:
            z_lift = 0.0
            cum_height_mm += paper_thick_mm

        # TRUE Z-PLANE STATE TRANSITION!
        layer_z_plane_idx = cur_z_plane_idx
        if bonding in ("FOAM_TAPE", "SHAKER_WALL_2X", "FOLD_TAB_GLUE"):
            cur_z_plane_idx += 1
            layer_z_plane_idx = cur_z_plane_idx
            # CRITICAL FIX: RESET cur_z_plane_mask to ONLY this newly lifted sheet!
            cur_z_plane_mask = m_full.copy()
        elif bonding == "ACETATE_GLUE":
            # Acetate is a thin 0.15 mm film sandwiched between the rigid shaker wall (L5) and outer bezel (L7);
            # keep cur_z_plane_mask = rigid shaker wall underneath so the full outer bezel (including lid/pedestal) stays supported!
            pass
        else:  # FLAT_GLUE co-planar at current Z-plane
            cur_z_plane_mask = cur_z_plane_mask | m_full

        # SEALED HARD-GATE CHECKS v4
        fail_reasons = []
        if foam_over_air_px > 0:
            fail_reasons.append(f"foam_over_air_px={foam_over_air_px}")
        if indep_bleed_px > 0:
            fail_reasons.append(f"independent_bleed_px={indep_bleed_px}")
        if over_void > 0:
            fail_reasons.append(f"floating_over_void={over_void}")
        if cum_height_mm > max_stack_mm + 0.5:
            fail_reasons.append(f"height_exceeded={cum_height_mm:.2f}mm")
        if piece_audit["sub_kerf_fail_pieces"] > 0:
            fail_reasons.append(f"sub_kerf_pieces={piece_audit['sub_kerf_fail_pieces']}")
        if skel_audit["skel_interior_px"] > 20 and skel_audit["sub_kerf_interior_pct"] > max_skel_sub_kerf_pct:
            fail_reasons.append(
                f"skel_neck_sub_kerf={skel_audit['sub_kerf_interior_pct']}%>{max_skel_sub_kerf_pct}% "
                f"(min={skel_audit['min_interior_strut_mm']}mm)"
            )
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
                fail_reasons.append("fold_panel_missing_lr_edge_contact")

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
            "shaker_watertight": shaker_watertight,
            "shaker_placed_foam_watertight": shaker_placed_wt,
            "shaker_cavity_mm2": shaker_cavity_mm2,
            "fold_panel_touches_lr": fold_panel_touches_lr,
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
    total_pieces = sum((r["piece_audit"]["total_pieces"] if r.get("piece_audit") else 0) for r in layer_reports[1:])
    max_single_layer_pcs = max(((r["piece_audit"]["total_pieces"] if r.get("piece_audit") else 0) for r in layer_reports[1:]), default=0)
    auto_demoted_cnt = sum(1 for r in layer_reports if r.get("auto_demoted_reason"))
    worst_cantilever = max((r["max_geodesic_cantilever_mm"] for r in layer_reports), default=0.0)
    all_layers_pass = all(r["pass"] for r in layer_reports)
    n_foam_layers = sum(1 for r in layer_reports if r["bonding"] in ("FOAM_TAPE", "SHAKER_WALL_2X"))
    n_fold_panels = sum(1 for r in layer_reports if r["bonding"] == "FOLD_TAB_GLUE")
    n_glue_layers = sum(1 for r in layer_reports if r["bonding"] in ("FLAT_GLUE", "ACETATE_GLUE", "FOLD_TAB_GLUE"))

    # Open-work visibility audit on T2a / T2b
    bondings_out = [r["bonding"] for r in layer_reports]
    openwork_audit = audit_openwork_cutout_visibility(layer_masks_back_to_front, bondings_out) if topo_u.startswith(("T2A", "T2B")) else []

    # STACK-LEVEL HARD GATES v4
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

    hard_gate_pass = all_layers_pass and (len(stack_fail_reasons) == 0)

    return {
        "certifier_version": "v4_true_physical_z_plane",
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
        "total_non_base_pieces": total_pieces,
        "max_single_layer_pieces": max_single_layer_pcs,
        "worst_geodesic_cantilever_mm": round(worst_cantilever, 2),
        "openwork_audit": openwork_audit,
        "tunnel_meta": tunnel_meta,
        "stack_fail_reasons": stack_fail_reasons,
        "hard_gate_pass": hard_gate_pass,
        "layers": layer_reports,
    }


# ===========================================================================
# 4. ROUND 13 GENERALIZED ZERO-HAND-CODING EXTRACTOR & MULTI-TOPOLOGY PLANNER
# ===========================================================================
def rgb_to_true_lab(img_rgb):
    lab = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= (100.0 / 255.0)
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def true_lab_to_rgb_hex(lab_vec):
    arr = np.array([[
        np.clip(lab_vec[0] * 255.0 / 100.0, 0, 255),
        np.clip(lab_vec[1] + 128.0, 0, 255),
        np.clip(lab_vec[2] + 128.0, 0, 255),
    ]], dtype=np.uint8).reshape(1, 1, 3)
    rgb = cv2.cvtColor(arr, cv2.COLOR_LAB2RGB)[0, 0]
    return tuple(int(v) for v in rgb), "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def _make_frame_border(H, W, border_px):
    m = np.zeros((H, W), dtype=bool)
    m[:border_px, :] = True
    m[-border_px:, :] = True
    m[:, :border_px] = True
    m[:, -border_px:] = True
    return m


def _compute_morph_survival(mask_bool, r_open_px):
    area = int(mask_bool.sum())
    if area == 0:
        return 0.0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open_px + 1, 2 * r_open_px + 1))
    opened = cv2.morphologyEx(mask_bool.astype(np.uint8), cv2.MORPH_OPEN, k)
    return float(opened.sum()) / area


def _detect_radial_symmetry_fold(img_rgb, roi_mask):
    H, W, _ = img_rgb.shape
    ys, xs = np.where(roi_mask)
    if len(ys) < 100:
        return 1, 0.0
    cy, cx = float(ys.mean()), float(xs.mean())
    r_max = 0.44 * min(ys.max() - ys.min(), xs.max() - xs.min())
    if r_max < 30:
        return 1, 0.0
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    rs = np.linspace(r_max * 0.18, r_max * 0.92, 48)
    ths = np.linspace(0.0, 2.0 * math.pi, 288, endpoint=False)
    rr, tt = np.meshgrid(rs, ths, indexing="ij")
    sx = np.clip(np.round(cx + rr * np.cos(tt)).astype(int), 0, W - 1)
    sy = np.clip(np.round(cy + rr * np.sin(tt)).astype(int), 0, H - 1)
    polar = gray[sy, sx]
    polar_z = polar - polar.mean(axis=1, keepdims=True)
    denom = float(np.sum(polar_z * polar_z)) + 1e-6

    best_k, best_corr = 1, 0.0
    for K in (8, 12, 6):
        shift = 288 // K
        rolled = np.roll(polar_z, shift, axis=1)
        corr = float(np.sum(polar_z * rolled)) / denom
        if corr > best_corr:
            best_corr = corr
            best_k = K
    return best_k, best_corr


def _enforce_dk_mask_symmetry(mask_bool, cx, cy, K, thresh=0.92):
    H, W = mask_bool.shape
    m_f = mask_bool.astype(np.float32)
    acc = np.zeros((H, W), dtype=np.float32)
    dx_c = 2.0 * cx - (W - 1)
    for k in range(K):
        ang = 360.0 * k / K
        M = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot = cv2.warpAffine(m_f, M, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        acc += rot
        rot_flip = cv2.flip(rot, 1)
        if abs(dx_c) > 0.5:
            rot_flip = cv2.warpAffine(rot_flip, np.float32([[1, 0, dx_c], [0, 1, 0]]), (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        acc += rot_flip
    return (acc >= (K * thresh))


def _prune_cantilever_tips(struct_mask, sup_mask, px_per_mm, r_margin_mm=1.37, max_cant_mm=24.0, ds=2):
    H, W = struct_mask.shape
    h_ds, w_ds = max(32, H // ds), max(32, W // ds)
    ppm_ds = px_per_mm / ds
    m_ds = cv2.resize(struct_mask.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
    sup_ds = cv2.resize(sup_mask.astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
    ov_ds = m_ds & sup_ds
    edt_mm = ndimage.distance_transform_edt(np.pad(ov_ds, 1, constant_values=False))[1:-1, 1:-1] / ppm_ds
    safe_dot = edt_mm >= (r_margin_mm + 1.25 + 0.25)

    if not np.any(safe_dot):
        return np.zeros((H, W), dtype=bool), struct_mask.copy()

    ys, xs = np.where(safe_dot)
    seeds = list(zip(ys.tolist(), xs.tolist()))
    gdist = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
    keep_ds = m_ds & np.isfinite(gdist) & (gdist <= max_cant_mm)
    keep_full = cv2.resize(keep_ds.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool) & struct_mask
    keep_full = prune_sub_kerf_components(keep_full, px_per_mm, min_area_mm2=12.0, min_width_mm=1.4)

    ov_full = keep_full & sup_mask
    edt_full = ndimage.distance_transform_edt(np.pad(ov_full, 1, constant_values=False))[1:-1, 1:-1] / px_per_mm
    safe_full = edt_full >= (r_margin_mm + 1.25 + 0.25)
    nc, lcc, _, _ = cv2.connectedComponentsWithStats(keep_full.astype(np.uint8), connectivity=8)
    valid_struct = np.zeros((H, W), dtype=bool)
    for cid in range(1, nc):
        cm = (lcc == cid)
        ov_frac = float((cm & sup_mask).sum()) / max(int(cm.sum()), 1)
        if np.any(cm & safe_full) and ov_frac >= 0.60:
            valid_struct |= cm

    split_off = struct_mask & ~valid_struct
    return valid_struct, split_off


def _build_open_perf_accordion_gussets(panel_h_pt, n_panels, gusset_w_pt=180.0):
    """
    R13 FIX:
    - Exact gusset height == panel_h_pt (certified in Certifier v4!).
    - Exact n_pleats == n_panels (certified in Certifier v4!).
    - IDENTICAL hex #D9CFC1 on Left & Right gussets so CriCanvas.Composition
      packs BOTH gussets cleanly onto 1 shared MARSMAT85X11 mat!
    """
    gx0, gy0 = 0.0, 0.0
    gw, gh = gusset_w_pt, float(panel_h_pt)
    n_pleats = max(1, int(n_panels))
    gusset_outer = f"M {gx0:.2f} {gy0:.2f} L {gx0+gw:.2f} {gy0:.2f} L {gx0+gw:.2f} {gy0+gh:.2f} L {gx0:.2f} {gy0+gh:.2f} Z"
    dashes = []
    for k in range(1, n_pleats + 1):
        px = gx0 + k * (gw / (n_pleats + 1))
        y_cur = gy0 + 8.0
        while y_cur + 8.50 < gy0 + gh - 8.0:
            dashes.append(f"M {px:.2f} {y_cur:.2f} L {px:.2f} {y_cur+8.50:.2f}")
            y_cur += 14.17
    extra = [
        f'  <g id="L98_Accordion_Gusset_Left_OpenPerf"><path fill="#D9CFC1" fill-rule="nonzero" d="{gusset_outer} {" ".join(dashes)}"/></g>',
        f'  <g id="L99_Accordion_Gusset_Right_OpenPerf"><path fill="#D9CFC1" fill-rule="nonzero" d="{gusset_outer} {" ".join(dashes)}"/></g>',
    ]
    return extra, len(dashes), {"n_pleats": n_pleats, "gusset_height_pt": round(gh, 2), "panel_height_pt": round(panel_h_pt, 2)}


def _amodal_complete_horizon_terrain(raw_mask, px_per_mm):
    """
    R13 TRUE AMODAL LOWER-HORIZON TERRAIN COMPLETION:
    Given a landscape horizon cluster (mountains, treeline, seabed, floor) that has been
    occluded/notched by foreground heroes (camper van, shipwreck, potted plants),
    smoothly interpolate its upper skyline contour y_top(x) across occluded hero gaps
    and extend the terrain sheet solidly downward to the bottom border H - 1!
    """
    H, W = raw_mask.shape
    # Ignore stray pixels in the very top 6% border when measuring the horizon skyline
    y_guard = int(round(H * 0.06))
    work = raw_mask.copy()
    work[:y_guard, :] = False

    has_col = np.any(work, axis=0)
    if float(has_col.mean()) < 0.35:
        return ndimage.binary_fill_holes(raw_mask)

    # For each column with terrain pixels, find its upper horizon y_top(x)
    # Use the 10th percentile / top-most continuous mass to avoid stray floating dust above skyline
    y_top = np.full(W, np.nan, dtype=np.float32)
    for x in range(W):
        ys = np.where(work[:, x])[0]
        if len(ys) >= max(3, int(round(1.5 * px_per_mm))):
            y_top[x] = float(ys[0])

    valid_x = np.where(np.isfinite(y_top))[0]
    if len(valid_x) < max(10, int(W * 0.25)):
        return ndimage.binary_fill_holes(raw_mask)

    # Interpolate upper skyline smoothly across hero-occluded columns!
    all_x = np.arange(W, dtype=np.float32)
    y_interp = np.interp(all_x, valid_x.astype(np.float32), y_top[valid_x])
    # Gentle median filter to remove 1-px vertical jaggies at hero edges while preserving peaks/pines!
    k_med = max(3, int(round(1.2 * px_per_mm)) | 1)
    y_smooth = ndimage.median_filter(y_interp, size=k_med)
    # Take the higher (smaller y) of original terrain vs interpolated skyline so original peaks/trees stay 100% intact!
    yy = np.arange(H)[:, None]
    amodal_fill = yy >= np.round(y_smooth)[None, :]
    return raw_mask | amodal_fill


def extract_cardstock_layers_r13(
    img_rgb,
    w_mm=139.7,
    K_target=7,
    K_init=14,
    mode="auto",
    shaker_dome=False,
    t7_foam_recess=False,
):
    """
    Round 13 Zero-Hand-Coding Prompt-to-Cardstock Extractor & Multi-Topology Planner:
    - T1: True Amodal Lower-Horizon Terrain Completion + Live FgHeroAccent ordering +
          Circular Frame Preservation + True Physical Z-Plane sequential foam support!
    - T2a / T2b: Open-Work Progressive Filigree Lattice Architecture (ZERO solid core_disc
          pancakes! 100% exposed cutout windows, preserved zentangle/wolf/owl/mandala detail!)
    - T7: Top-Layer 1-Piece Leading + Local Skeleton Neck Repair + Outward Window Sash
          for recessed foam (ZERO stained-glass border erasure!)
    - T8: Spatial Connected-Component + Silhouette Neck-Waist Cavity Enclosure (ZERO pedestal leak!)
    - T6: Strictly 1-piece connected tunnel panels + matched pleats & full panel-height gussets!
    """
    H, W, _ = img_rgb.shape
    ppm = W / w_mm

    im_f = cv2.bilateralFilter(img_rgb, 7, 28, 28)
    lab = rgb_to_true_lab(im_f)
    L_ch, a_ch, b_ch = lab[..., 0], lab[..., 1], lab[..., 2]
    chroma = np.hypot(a_ch, b_ch)

    lab_flip = np.ascontiguousarray(lab[:, ::-1, :])
    d_sym_lab = np.linalg.norm(lab - lab_flip, axis=2)
    sym_corr = 1.0 - float(np.abs(img_rgb.astype(float) - img_rgb[:, ::-1, :].astype(float)).mean()) / 255.0
    asym_raw = (d_sym_lab > 18.0)
    k_as = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.0 * ppm))),) * 2)
    asym_clean = cv2.morphologyEx(asym_raw.astype(np.uint8), cv2.MORPH_OPEN, k_as).astype(bool)
    asym_protect = cv2.dilate(asym_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(2.5 * ppm))),) * 2)).astype(bool)
    asym_protected_pct = round(100.0 * float(asym_clean.mean()), 2)

    # Step 1: Exterior white studio backdrop detection
    border_mask = _make_frame_border(H, W, max(4, int(round(min(H, W) * 0.015))))
    border_L = float(np.median(L_ch[border_mask]))
    border_C = float(np.median(chroma[border_mask]))
    border_std = float(np.std(L_ch[border_mask]))
    has_white_backdrop = (border_L > 86.0) and (border_C < 10.0) and (border_std < 8.0)

    if has_white_backdrop:
        bg_lab = np.median(lab[border_mask], axis=0)
        d_bg = np.linalg.norm(lab - bg_lab[None, None, :], axis=2)
        bg_cand = (d_bg < 10.5).astype(np.uint8)
        ff = bg_cand.copy()
        m_ff = np.zeros((H + 2, W + 2), np.uint8)
        for bx in range(0, W, max(1, W // 20)):
            if ff[0, bx] == 1: cv2.floodFill(ff, m_ff, (bx, 0), 2)
            if ff[H - 1, bx] == 1: cv2.floodFill(ff, m_ff, (bx, H - 1), 2)
        for by in range(0, H, max(1, H // 20)):
            if ff[by, 0] == 1: cv2.floodFill(ff, m_ff, (0, by), 2)
            if ff[by, W - 1] == 1: cv2.floodFill(ff, m_ff, (W - 1, by), 2)
        fg_raw = (ff != 2)
        fg_clean = clean_cuttable_mask(fg_raw, ppm, min_feature_mm=1.2, min_area_mm2=25.0)
        k_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.6 * ppm))),) * 2)
        fg_closed = cv2.morphologyEx(fg_clean.astype(np.uint8), cv2.MORPH_CLOSE, k_br).astype(bool)
        nc, lcc, scc, _ = cv2.connectedComponentsWithStats(fg_closed.astype(np.uint8))
        if nc > 1:
            best_c = 1 + int(np.argmax(scc[1:, cv2.CC_STAT_AREA]))
            roi_mask = ndimage.binary_fill_holes(lcc == best_c)
        else:
            roi_mask = np.ones((H, W), dtype=bool)
    else:
        roi_mask = np.ones((H, W), dtype=bool)

    dk_fold, dk_corr = _detect_radial_symmetry_fold(img_rgb, roi_mask) if has_white_backdrop else (1, 0.0)
    roi_circ = 0.0
    if has_white_backdrop:
        cnts_r, _ = cv2.findContours(roi_mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts_r:
            c_r = max(cnts_r, key=cv2.contourArea)
            a_r = cv2.contourArea(c_r)
            p_r = cv2.arcLength(c_r, True)
            roi_circ = 4.0 * math.pi * a_r / max(p_r * p_r, 1e-6)
    is_radial_dk = (mode == "T2b") or (mode == "auto" and has_white_backdrop and not shaker_dome and dk_fold >= 6 and dk_corr >= 0.55)
    is_bilateral = (mode == "T2a") or (mode == "auto" and has_white_backdrop and not shaker_dome and not is_radial_dk and sym_corr >= 0.945 and roi_circ >= 0.22)

    # Step 2: True Scaled CIE Lab Over-Segmentation (K_init=14)
    roi_labs = lab[roi_mask]
    roi_chroma = chroma[roi_mask]
    rng = np.random.default_rng(123)
    n_roi = len(roi_labs)
    idx_u = rng.choice(n_roi, size=min(30000, n_roi), replace=False)
    p_ch = (roi_chroma + 2.0) ** 1.6
    p_ch /= p_ch.sum()
    idx_c = rng.choice(n_roi, size=min(10000, n_roi), replace=True, p=p_ch)
    sample = roi_labs[np.concatenate([idx_u, idx_c])].astype(np.float32)

    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.15)
    cv2.setRNGSeed(123)
    _, _, centers = cv2.kmeans(sample, K_init, None, crit, 5, cv2.KMEANS_PP_CENTERS)

    lbl_map = np.full((H, W), -1, dtype=np.int32)
    dists_roi = np.linalg.norm(roi_labs[:, None, :] - centers[None, :, :], axis=2)
    lbl_map[roi_mask] = np.argmin(dists_roi, axis=1)

    # Step 3: Dark Structural Outline / Leading Detection
    dark_backer_id = None
    active_ids = [k for k in range(K_init) if int((lbl_map == k).sum()) >= 20]
    if has_white_backdrop and not shaker_dome:
        dark_cands = []
        for k in active_ids:
            ck = centers[k]
            c_ch = float(math.hypot(ck[1], ck[2]))
            if ck[0] < 32.0 and c_ch < 22.0:
                dark_cands.append((ck[0], k))
        if dark_cands:
            dark_cands.sort()
            dark_backer_id = dark_cands[0][1]
            for (l_val, dk) in dark_cands[1:]:
                if l_val < 28.0:
                    lbl_map[lbl_map == dk] = dark_backer_id
            active_ids = [k for k in range(K_init) if int((lbl_map == k).sum()) >= 20]

    # Step 4: Feature-Width-Aware Hue-Neighbor Merging WITH Dark-Hero Protection
    r_open_eval = max(1, int(round(0.45 * 1.15 * ppm)))
    k3 = np.ones((3, 3), dtype=np.uint8)
    roi_area = max(int(roi_mask.sum()), 1)
    border_ring_eval = _make_frame_border(H, W, max(6, int(round(3.0 * ppm))))
    border_px_tot = max(int(border_ring_eval.sum()), 1)

    def _cluster_stats(cid):
        m = (lbl_map == cid)
        area = int(m.sum())
        if area == 0:
            return None
        lab_mean = lab[m].mean(axis=0)
        C = float(math.hypot(lab_mean[1], lab_mean[2]))
        H_deg = float(math.degrees(math.atan2(lab_mean[2], lab_mean[1]))) % 360.0
        surv = _compute_morph_survival(m, r_open_eval)
        bc = float((m & border_ring_eval).sum()) / border_px_tot
        return {
            "id": cid, "mask": m, "area": area, "area_pct": 100.0 * area / roi_area,
            "lab": lab_mean, "L": float(lab_mean[0]), "C": C, "H": H_deg, "survival": surv, "b_contact": bc,
        }

    merge_log = []
    max_non_dark = (K_target - 1) if dark_backer_id is not None else K_target
    min_non_dark = max(4, max_non_dark - 1)

    for _round in range(K_init):
        non_dark = [k for k in active_ids if k != dark_backer_id]
        stats = {k: _cluster_stats(k) for k in non_dark}
        stats = {k: v for k, v in stats.items() if v is not None}
        non_dark = list(stats.keys())
        if len(non_dark) <= min_non_dark:
            break

        fragile_ids = [k for k in non_dark if stats[k]["survival"] < 0.65 or stats[k]["area_pct"] < 0.70]
        if not ((len(non_dark) > max_non_dark) or (len(fragile_ids) > 0)):
            break

        dil = {k: cv2.dilate(stats[k]["mask"].astype(np.uint8), k3).astype(bool) for k in non_dark}
        best_pair = None
        best_cost = 1e9
        best_meta = None

        for idx_a in range(len(non_dark)):
            ka = non_dark[idx_a]; sa = stats[ka]
            for idx_b in range(idx_a + 1, len(non_dark)):
                kb = non_dark[idx_b]; sb = stats[kb]
                dE = float(np.linalg.norm(sa["lab"] - sb["lab"]))
                dL = abs(sa["L"] - sb["L"])
                dh = abs(sa["H"] - sb["H"])
                dh = min(dh, 360.0 - dh)
                both_chroma = (sa["C"] > 14.0) and (sb["C"] > 14.0)
                if both_chroma and dh > 45.0:
                    hue_pen = 2.8 + (dh - 45.0) / 28.0
                elif both_chroma and dh > 26.0:
                    hue_pen = 1.4
                else:
                    hue_pen = 1.0

                frame_vs_interior_pen = 1.0
                if not has_white_backdrop:
                    one_frame = (sa["b_contact"] > 0.22 and sb["b_contact"] < 0.08) or (sb["b_contact"] > 0.22 and sa["b_contact"] < 0.08)
                    if one_frame and (dL >= 9.0 or dE >= 12.0):
                        frame_vs_interior_pen = 3.6

                contact_px = int((dil[ka] & stats[kb]["mask"]).sum())
                min_perim_proxy = max(math.sqrt(min(sa["area"], sb["area"])), 10.0)
                contact_ratio = min(1.0, contact_px / (min_perim_proxy * 2.5))
                contact_mult = 1.0 - 0.42 * contact_ratio

                rescue_mult = 1.0
                if (ka in fragile_ids or kb in fragile_ids) and hue_pen <= 1.45 and frame_vs_interior_pen <= 1.5:
                    union_surv = _compute_morph_survival(sa["mask"] | sb["mask"], r_open_eval)
                    surv_gain = union_surv - min(sa["survival"], sb["survival"])
                    if surv_gain > 0.08:
                        rescue_mult = 0.48
                    elif union_surv > 0.72:
                        rescue_mult = 0.68

                cost = dE * hue_pen * frame_vs_interior_pen * contact_mult * rescue_mult
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (ka, kb)
                    best_meta = {"dE": round(dE, 1), "dL": round(dL, 1), "dh_deg": round(dh, 1), "cost": round(cost, 1)}

        if best_pair is None or (len(non_dark) <= max_non_dark and best_cost > 24.0):
            break

        ka, kb = best_pair
        keep_id, drop_id = (ka, kb) if stats[ka]["area"] >= stats[kb]["area"] else (kb, ka)
        _, hex_keep = true_lab_to_rgb_hex(stats[keep_id]["lab"])
        _, hex_drop = true_lab_to_rgb_hex(stats[drop_id]["lab"])
        lbl_map[lbl_map == drop_id] = keep_id
        active_ids.remove(drop_id)
        merge_log.append({"merged": f"{hex_drop} -> {hex_keep}", **best_meta})

    final_non_dark = [k for k in active_ids if k != dark_backer_id]

    # =======================================================================
    # BRANCH A: 100% GENERIC T8 SHAKER WITH SPATIAL CC + NECK-WAIST ENCLOSURE
    #           (ZERO PEDESTAL CAVITY LEAK! ZERO SNOWGLOBE HARDCODING!)
    # =======================================================================
    if shaker_dome or mode == "T8":
        topology = "T8_SHAKER_GENERIC"
        roi_edt_mm = ndimage.distance_transform_edt(roi_mask) / ppm
        outer_halo_band = roi_mask & (roi_edt_mm <= 4.5)
        cl_all = []
        for k in active_ids:
            m = roi_mask & (lbl_map == k)
            if int(m.sum()) < 40:
                continue
            lm = lab[m].mean(axis=0)
            _, hx = true_lab_to_rgb_hex(lm)
            outer_frac = float((m & outer_halo_band).sum()) / max(int(m.sum()), 1)
            cl_all.append({
                "id": k, "mask": m, "area": int(m.sum()), "lab": lm, "L": float(lm[0]),
                "C": float(math.hypot(lm[1], lm[2])), "hex": hx, "outer_frac": outer_frac,
            })

        shaker_roi = roi_mask.copy()
        for c in cl_all:
            if c["L"] > 84.0 and c["C"] < 14.0 and c["outer_frac"] > 0.72:
                shaker_roi = shaker_roi & ~c["mask"]
        shaker_roi = clean_cuttable_mask(shaker_roi, ppm, min_feature_mm=2.0, min_area_mm2=50.0)
        nc_s, lcc_s, scc_s, _ = cv2.connectedComponentsWithStats(shaker_roi.astype(np.uint8))
        if nc_s > 1:
            shaker_roi = ndimage.binary_fill_holes(lcc_s == (1 + int(np.argmax(scc_s[1:, cv2.CC_STAT_AREA]))))

        wall_w_mm = 10.8
        r_wall = max(2, int(round(wall_w_mm * ppm)))
        k_wall = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wall + 1, 2 * r_wall + 1))
        core_interior = cv2.erode(shaker_roi.astype(np.uint8), k_wall).astype(bool)

        best_bg = max(
            [c for c in cl_all if np.any(c["mask"] & core_interior)],
            key=lambda c: int((c["mask"] & core_interior).sum()),
        )

        # R13 SPATIAL CONNECTED-COMPONENT ENCLOSURE + SILHOUETTE NECK-WAIST DETECTOR!
        # 1. Select ONLY the largest spatial connected component of best_bg inside core_interior
        #    (immediately isolates the upper globe sky from any disconnected dark pedestal!)
        bg_in_core = best_bg["mask"] & core_interior
        nc_bg, lcc_bg, scc_bg, _ = cv2.connectedComponentsWithStats(bg_in_core.astype(np.uint8), connectivity=8)
        if nc_bg > 1:
            bg_main_cc = (lcc_bg == (1 + int(np.argmax(scc_bg[1:, cv2.CC_STAT_AREA]))))
        else:
            bg_main_cc = bg_in_core

        ys_bg, _ = np.where(bg_main_cc)
        y_bg_min, y_bg_max, y_bg_mid = int(ys_bg.min()), int(ys_bg.max()), int(round(ys_bg.mean()))

        # 2. Scan silhouette width profile w(y) outward from y_bg_mid to find neck constrictions
        #    (e.g., snowglobe collar waist separating dome from pedestal, OR mason jar neck below lid!)
        row_w = shaker_roi.sum(axis=1).astype(float)
        ys_r = np.where(row_w > 0)[0]
        y_roi_min, y_roi_max = int(ys_r.min()), int(ys_r.max())
        # Smooth width profile slightly
        row_w_sm = ndimage.uniform_filter1d(row_w, size=max(5, int(round(2.5 * ppm))))
        w_chamber_max = float(row_w_sm[max(y_roi_min, y_bg_min):min(y_roi_max + 1, y_bg_max + int(30 * ppm))].max())

        # Find downward neck waist (where width drops to a local min < 0.78*w_max and then flares back out!)
        cav_y1 = y_roi_max
        min_w_seen = w_chamber_max
        min_y_seen = y_bg_mid
        for ry in range(y_bg_mid + 5, y_roi_max - 5):
            if row_w_sm[ry] < min_w_seen:
                min_w_seen = row_w_sm[ry]
                min_y_seen = ry
            elif min_w_seen < 0.78 * w_chamber_max and row_w_sm[ry] >= min_w_seen * 1.045:
                # Confirmed neck constriction -> pedestal/base starts below min_y_seen!
                cav_y1 = min_y_seen - int(round(3.5 * ppm))
                break

        # Also check upward neck waist (e.g., jar neck under wider screw-cap lid!)
        cav_y0 = y_roi_min
        min_w_up = w_chamber_max
        min_y_up = y_bg_mid
        for ry in range(y_bg_mid - 5, y_roi_min + 5, -1):
            if row_w_sm[ry] < min_w_up:
                min_w_up = row_w_sm[ry]
                min_y_up = ry
            elif min_w_up < 0.80 * w_chamber_max and row_w_sm[ry] >= min_w_up * 1.03:
                cav_y0 = min_y_up + int(round(2.5 * ppm))
                break

        # Refine cav_y0 / cav_y1 with bg_main_cc upper/lower bounds and bezel lid exclusion
        # Exclude top rows above y_bg_min where bg_main_cc is absent (like mason jar lid!)
        cav_y0 = max(cav_y0, y_bg_min - int(round(1.5 * ppm)))
        # Below y_bg_max, allow interior foreground scene (snow village / ferns) ONLY up to cav_y1
        # and stop if a solid non-backdrop bezel bar spans >= 82% of core width!
        bezel_cands_pre = [c for c in cl_all if c["id"] != best_bg["id"] and not (c["L"] > 84.0 and c["C"] < 14.0 and c["outer_frac"] > 0.72)]
        # Also ensure cavity_mask never includes rows strictly below cav_y1!
        cav_band = np.zeros((H, W), dtype=bool)
        cav_band[max(0, cav_y0):min(H, cav_y1 + 1), :] = True
        cavity_raw = core_interior & cav_band
        k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(5.0 * ppm))),) * 2)
        cavity_raw = cv2.morphologyEx(cavity_raw.astype(np.uint8), cv2.MORPH_OPEN, k_sm).astype(bool)
        cavity_raw = ndimage.binary_fill_holes(cavity_raw)

        nc_cv, lcc_cv, scc_cv, _ = cv2.connectedComponentsWithStats(cavity_raw.astype(np.uint8))
        if nc_cv > 1:
            # Pick the CC that overlaps bg_main_cc the most!
            best_cv = max(range(1, nc_cv), key=lambda cid: int(((lcc_cv == cid) & bg_main_cc).sum()))
            cavity_mask = (lcc_cv == best_cv)
        else:
            cavity_mask = core_interior.copy()

        shaker_wall = clean_cuttable_mask(shaker_roi & ~cavity_mask, ppm, min_feature_mm=2.5, min_area_mm2=40.0)
        cavity_mask = _flood_fill_enclosed_cavity(shaker_wall)
        r_acet = max(2, int(round(6.0 * ppm)))
        acetate_sheet = clean_cuttable_mask(
            cv2.dilate(cavity_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_acet + 1, 2 * r_acet + 1))).astype(bool) & shaker_roi,
            ppm, min_feature_mm=2.0, min_area_mm2=40.0,
        )

        bezel_cl = max(bezel_cands_pre, key=lambda c: int((c["mask"] & shaker_wall).sum())) if bezel_cands_pre else best_bg
        bezel_hex = bezel_cl["hex"]
        wall_rgb = hex_to_rgb(bezel_hex)
        wall_hex = "#{:02X}{:02X}{:02X}".format(max(0, wall_rgb[0] - 8), max(0, wall_rgb[1] - 8), max(0, wall_rgb[2] - 8))

        interior_items = []
        for c in cl_all:
            if c["id"] == best_bg["id"]:
                continue
            if c["L"] > 84.0 and c["C"] < 14.0 and c["outer_frac"] > 0.72:
                continue
            m_in = clean_cuttable_mask(c["mask"] & cavity_mask, ppm, min_feature_mm=0.95, min_area_mm2=4.5, close_first=True)
            nc_i, lcc_i, scc_i, _ = cv2.connectedComponentsWithStats(m_in.astype(np.uint8), connectivity=8)
            if nc_i - 1 > 22:
                areas_i = sorted([int(scc_i[ci, cv2.CC_STAT_AREA]) for ci in range(1, nc_i)], reverse=True)
                thr_i = areas_i[min(21, len(areas_i) - 1)]
                m_in = np.zeros((H, W), dtype=bool)
                for ci in range(1, nc_i):
                    if int(scc_i[ci, cv2.CC_STAT_AREA]) >= thr_i:
                        m_in |= (lcc_i == ci)
                m_in = prune_sub_kerf_components(m_in, ppm, min_area_mm2=3.0, min_width_mm=0.88)
            if int(m_in.sum()) < int(10.0 * (ppm ** 2)):
                continue
            interior_items.append((int(m_in.sum()), c["hex"], m_in, c["id"]))

        interior_items.sort(key=lambda t: -t[0])
        interior_items = interior_items[:4]

        # Exterior bezel accent trims (up to 2 distinct colors on pedestal/lid, e.g., gold + navy pedestal!)
        trim_layers = []
        for c in bezel_cands_pre:
            if c["id"] == bezel_cl["id"]:
                continue
            tm = clean_cuttable_mask(c["mask"] & shaker_wall, ppm, min_feature_mm=1.0, min_area_mm2=6.0, close_first=True)
            a_tm = int(tm.sum())
            if a_tm >= int(18.0 * (ppm ** 2)):
                nc_t, lcc_t, scc_t, _ = cv2.connectedComponentsWithStats(tm.astype(np.uint8), connectivity=8)
                if nc_t - 1 > 10:
                    areas_t = sorted([int(scc_t[ci, cv2.CC_STAT_AREA]) for ci in range(1, nc_t)], reverse=True)
                    thr_t = areas_t[9]
                    tm2 = np.zeros((H, W), dtype=bool)
                    for ci in range(1, nc_t):
                        if int(scc_t[ci, cv2.CC_STAT_AREA]) >= thr_t:
                            tm2 |= (lcc_t == ci)
                    tm = prune_sub_kerf_components(tm2, ppm, min_area_mm2=3.0, min_width_mm=0.88)
                if np.any(tm):
                    trim_layers.append((a_tm, c["hex"], tm))
        # Also check if best_bg itself appears on the pedestal (disconnected from cavity!) -> pedestal panel!
        ped_bg = clean_cuttable_mask(best_bg["mask"] & shaker_wall, ppm, min_feature_mm=1.2, min_area_mm2=14.0, close_first=True)
        if int(ped_bg.sum()) >= int(25.0 * (ppm ** 2)):
            trim_layers.append((int(ped_bg.sum()), best_bg["hex"], ped_bg))
        trim_layers.sort(key=lambda t: -t[0])
        trim_layers = trim_layers[:2]

        masks = [shaker_roi.copy()]
        colors = [best_bg["hex"]]
        names = [f"L00_BaseBackdrop_{best_bg['hex'].lstrip('#')}"]
        forced_modes = ["BASE"]
        for idx_i, (_, hx_i, m_i, _) in enumerate(interior_items, start=1):
            masks.append(repair_local_skeleton_necks(m_i, ppm, target_min_mm=0.90, clip_mask=shaker_roi))
            colors.append(hx_i)
            names.append(f"L{idx_i:02d}_InteriorScene_{hx_i.lstrip('#')}")
            forced_modes.append("FLAT_GLUE")

        idx_w = len(masks)
        masks.extend([shaker_wall, acetate_sheet, shaker_wall.copy()])
        colors.extend([wall_hex, "#E8F4F8", bezel_hex])
        names.extend([
            f"L{idx_w:02d}_ShakerWall_2X_Watertight",
            f"L{idx_w+1:02d}_ClearAcetate_Window",
            f"L{idx_w+2:02d}_OuterBezel_{bezel_hex.lstrip('#')}",
        ])
        forced_modes.extend(["SHAKER_WALL_2X", "ACETATE_GLUE", "FLAT_GLUE"])

        for _, th_x, tm_m in trim_layers:
            masks.append(repair_local_skeleton_necks(tm_m, ppm, target_min_mm=0.90, clip_mask=shaker_wall))
            colors.append(th_x)
            names.append(f"L{len(masks)-1:02d}_BezelAccent_{th_x.lstrip('#')}")
            forced_modes.append("FLAT_GLUE")

        # Measure pedestal leak (should be 0% of cavity below cav_y1!)
        pedestal_leak_px = int((cavity_mask[min(H, cav_y1 + 2):, :]).sum()) if cav_y1 < y_roi_max else 0

        return {
            "topology": topology, "masks": masks, "colors": colors, "names": names, "ppm": ppm,
            "forced_modes": forced_modes,
            "merge_log": merge_log, "bilateral_applied": False, "sym_corr": round(sym_corr, 3),
            "shaker_cavity_pct": round(100.0 * float(cavity_mask.mean()), 1),
            "shaker_neck_cutoff_y": cav_y1 if cav_y1 < y_roi_max else None,
            "shaker_pedestal_leak_px": pedestal_leak_px,
        }

    # =======================================================================
    # BRANCH B: T7 TOP-LAYER LEADING + LOCAL NECK REPAIR + OUTWARD FOAM SASH
    # =======================================================================
    if has_white_backdrop and dark_backer_id is not None:
        dark_mask_raw = roi_mask & (lbl_map == dark_backer_id)
        dark_dil = cv2.dilate(dark_mask_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.6 * ppm))),) * 2)).astype(bool)
        color_pixels = roi_mask & ~dark_mask_raw
        dark_adj_frac = float((dark_dil & color_pixels).sum()) / max(int(color_pixels.sum()), 1)
        dark_area_frac = float(dark_mask_raw.sum()) / roi_area
        roi_er_rim = cv2.erode(roi_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(4.5 * ppm))),) * 2)).astype(bool)
        rim_band = roi_mask & ~roi_er_rim
        rim_dark_frac = float((dark_mask_raw & rim_band).sum()) / max(int(rim_band.sum()), 1)

        is_stained_glass = (mode == "T7") or (
            mode == "auto" and not is_radial_dk
            and rim_dark_frac >= 0.52 and 0.14 <= dark_area_frac <= 0.35
            and dark_adj_frac > 0.35 and roi_circ >= 0.65
        )
        if is_stained_glass:
            topology = "T7_STAINED_GLASS_TOP_LEADING"
            dark_lab = lab[dark_mask_raw].mean(axis=0)
            _, dark_hex = true_lab_to_rgb_hex(dark_lab)

            # R13 FIX: NEVER expand rim INWARD over the stained-glass border mosaic!
            # Keep inward leading border crisp at 2.4 mm; if t7_foam_recess=True,
            # expand an outward structural window sash (+6.4 mm OUTWARD) so ZERO border tiles are covered!
            inward_rim_mm = 2.4
            roi_er_in = cv2.erode(
                roi_mask.astype(np.uint8),
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(2.0 * inward_rim_mm * ppm))),) * 2),
            ).astype(bool)
            if t7_foam_recess:
                r_out_sash = max(3, int(round(6.6 * ppm)))
                k_out_sash = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_out_sash + 1, 2 * r_out_sash + 1))
                eff_roi = cv2.dilate(roi_mask.astype(np.uint8), k_out_sash).astype(bool)
                outer_lead_frame = eff_roi & ~roi_er_in
            else:
                eff_roi = roi_mask.copy()
                outer_lead_frame = roi_mask & ~roi_er_in

            r_lead_thicken = max(1, int(round(0.42 * ppm)))
            lead_thick = cv2.dilate(dark_mask_raw.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_lead_thicken + 1, 2 * r_lead_thicken + 1))).astype(bool)
            lead_cand = (lead_thick | outer_lead_frame) & eff_roi
            lead_clean = prune_sub_kerf_components(lead_cand, ppm, min_area_mm2=4.0, min_width_mm=0.90)
            nc_ld, lcc_ld, _, _ = cv2.connectedComponentsWithStats(lead_clean.astype(np.uint8), connectivity=8)
            leading_lattice = np.zeros((H, W), dtype=bool)
            for cid in range(1, nc_ld):
                cm = (lcc_ld == cid)
                if np.any(cm & outer_lead_frame):
                    leading_lattice |= cm

            # R13 TARGETED LOCAL SKELETON NECK THICKENING (fixes 3.3-4.0% thin lattice necks without bloating panes!)
            skel_before = audit_local_skeleton_strut_width(leading_lattice, ppm)
            leading_lattice = repair_local_skeleton_necks(leading_lattice, ppm, target_min_mm=0.94, clip_mask=eff_roi, max_iters=3)
            skel_after = audit_local_skeleton_strut_width(leading_lattice, ppm)
            leading_preserved_pct = round(100.0 * float((dark_mask_raw & leading_lattice).sum()) / max(int(dark_mask_raw.sum()), 1), 1)
            # Measure border mosaic preservation: % of original colored glass pixels NOT occluded by outer_lead_frame!
            orig_color_inside = roi_mask & ~dark_mask_raw
            border_mosaic_preserved_pct = round(100.0 * float((orig_color_inside & ~leading_lattice).sum()) / max(int(orig_color_inside.sum()), 1), 1)

            raw_mosaic_pcs = 0
            sheet_items = []
            for k in final_non_dark:
                raw_m = roi_mask & (lbl_map == k)
                raw_no_close = clean_cuttable_mask(raw_m, ppm, min_feature_mm=0.80, min_area_mm2=2.8, close_first=False)
                nc_r, _, _, _ = cv2.connectedComponentsWithStats(raw_no_close.astype(np.uint8), connectivity=8)
                raw_mosaic_pcs += max(0, nc_r - 1)

                if int(raw_m.sum()) < int(6.0 * (ppm ** 2)):
                    continue
                expanded = raw_m.copy()
                for _step in range(3):
                    dil_e = cv2.dilate(expanded.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))).astype(bool)
                    expanded = expanded | (dil_e & leading_lattice)
                amodal_sheet = clean_cuttable_mask(expanded & roi_mask, ppm, min_feature_mm=1.0, min_area_mm2=6.0, close_first=True)
                roi_in = cv2.erode(roi_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))).astype(bool)
                amodal_sheet = prune_sub_kerf_components(amodal_sheet & roi_in, ppm, min_area_mm2=4.5, min_width_mm=0.95)
                amodal_sheet = repair_local_skeleton_necks(amodal_sheet, ppm, target_min_mm=0.90, clip_mask=roi_in, max_iters=2)
                if int(amodal_sheet.sum()) < int(8.0 * (ppm ** 2)):
                    continue
                lab_m = lab[raw_m].mean(axis=0)
                _, hx = true_lab_to_rgb_hex(lab_m)
                sheet_items.append((int(raw_m.sum()), hx, amodal_sheet))

            sheet_items.sort(key=lambda t: -t[0])
            l0_sky_hex = sheet_items[0][1]
            masks = [eff_roi.copy()]
            colors = [l0_sky_hex]
            names = [f"L00_BaseGlassSheet_{l0_sky_hex.lstrip('#')}"]
            forced_modes = ["BASE"]

            for idx_s, (_, hx_s, sm_s) in enumerate(sheet_items[1:], start=1):
                masks.append(sm_s)
                colors.append(hx_s)
                names.append(f"L{idx_s:02d}_AmodalColorSheet_{hx_s.lstrip('#')}")
                forced_modes.append("FLAT_GLUE")

            masks.append(leading_lattice)
            colors.append(dark_hex)
            names.append(f"L{len(masks)-1:02d}_TopLeadingLattice_{dark_hex.lstrip('#')}")
            forced_modes.append("FOAM_TAPE" if t7_foam_recess else "FLAT_GLUE")

            return {
                "topology": topology, "masks": masks, "colors": colors, "names": names, "ppm": ppm,
                "forced_modes": forced_modes,
                "merge_log": merge_log, "bilateral_applied": False, "sym_corr": round(sym_corr, 3),
                "leading_preserved_pct": leading_preserved_pct,
                "border_mosaic_preserved_pct": border_mosaic_preserved_pct,
                "raw_mosaic_pieces_avoided": raw_mosaic_pcs,
                "t7_foam_recess": t7_foam_recess,
                "t7_skel_neck_before_pct": skel_before["sub_kerf_interior_pct"],
                "t7_skel_neck_after_pct": skel_after["sub_kerf_interior_pct"],
            }

        # ===================================================================
        # BRANCH C: R13 OPEN-WORK FILIGREE MULTI-LAYER T2a / T2b REDESIGN
        #           (ZERO SOLID core_disc PANCAKES! 100% EXPOSED CUTOUTS!)
        # ===================================================================
        elif is_radial_dk or is_bilateral:
            topology = f"T2b_RADIAL_D{dk_fold}_OPENWORK_MANDALA" if is_radial_dk else "T2a_BILATERAL_OPENWORK_ZENTANGLE"
            dark_lab = lab[dark_mask_raw].mean(axis=0)
            _, dark_hex = true_lab_to_rgb_hex(dark_lab)
            ys_r, xs_r = np.where(roi_mask)
            cy, cx = float(ys_r.mean()), float(xs_r.mean())
            rx_max = max(1.0, (xs_r.max() - xs_r.min()) * 0.5)
            ry_max = max(1.0, (ys_r.max() - ys_r.min()) * 0.5)
            yy, xx = np.mgrid[0:H, 0:W]
            rad_n = np.hypot((xx - cx) / rx_max, (yy - cy) / ry_max)

            if is_radial_dk:
                roi_clean = _enforce_dk_mask_symmetry(roi_mask, cx, cy, dk_fold, thresh=0.90)
                roi_clean = clean_cuttable_mask(ndimage.binary_fill_holes(roi_clean), ppm, min_feature_mm=2.0, min_area_mm2=50.0)
            else:
                roi_clean = roi_mask.copy()

            # Build true open-work color masks (ZERO pixel averaging! Preserve asymmetric moon/pocket-watch!)
            color_sheets = []
            for k in final_non_dark:
                raw_m = roi_clean & (lbl_map == k)
                if int(raw_m.sum()) < int(10.0 * (ppm ** 2)):
                    continue
                if is_radial_dk:
                    m_sym = _enforce_dk_mask_symmetry(raw_m, cx, cy, dk_fold, thresh=0.82) & roi_clean
                    if int(m_sym.sum()) < int(12.0 * (ppm ** 2)):
                        m_sym = raw_m.copy()
                else:
                    # Selective-asymmetry bilateral: preserve asymmetric focal regions 100% untouched!
                    m_flip = raw_m[:, ::-1]
                    m_sym = np.where(asym_protect, raw_m, raw_m | (m_flip & (rad_n > 0.62))) & roi_clean
                lab_m = lab[raw_m].mean(axis=0)
                _, hx = true_lab_to_rgb_hex(lab_m)
                r_mean = float(rad_n[raw_m].mean())
                area_f = float(raw_m.sum()) / roi_area
                # Compute foamability score (how much broad mass this color has for foam pads)
                edt_c = ndimage.distance_transform_edt(np.pad(m_sym, 1, constant_values=False))[1:-1, 1:-1] / ppm
                broad_area = float((edt_c >= 1.6).sum()) / roi_area
                color_sheets.append({
                    "r_mean": r_mean, "area_f": area_f, "broad_area": broad_area,
                    "hex": hx, "mask": m_sym, "raw_mask": raw_m, "L": float(lab_m[0]),
                })

            # Order color sheets back-to-front:
            # Outermost rich colors first (L1), mid-ring colors next (L2, L3), brightest/innermost highlights on top!
            color_sheets.sort(key=lambda s: (-2.2 * s["r_mean"] - 0.55 * s["area_f"] + 0.30 * (s["L"] / 100.0)))

            n_col = len(color_sheets)
            # Pick 3 or 4 structural foam-lifted open-work tiers, keeping the topmost delicate bright highlights
            # as FLAT_GLUE focal accents if we have >= 4 colors!
            n_foam_tiers = min(4, max(3, n_col - 1)) if n_col >= 4 else n_col
            foam_colors = color_sheets[:n_foam_tiers]
            top_accent_colors = color_sheets[n_foam_tiers:]

            # Structural dark filigree web (crisp dark outlines from AI artwork — NOT solid discs!)
            # Erode dark_mask_raw slightly to separate true open negative-space voids from thin 1-px lines
            wide_dark_voids = clean_cuttable_mask(
                dark_mask_raw & roi_clean, ppm, min_feature_mm=1.35, min_area_mm2=8.0, close_first=False,
            )
            if is_radial_dk:
                wide_dark_voids = _enforce_dk_mask_symmetry(wide_dark_voids, cx, cy, dk_fold, thresh=0.80) & roi_clean

            # Build TRUE NESTED OPEN-WORK FILIGREE TIERS FROM TOP DOWN (M_T subset M_{T-1} subset ... subset M_1 subset L0)!
            # Why top-down nesting?
            #   1. ZERO solid core_disc pancakes! Every tier is built directly from the ACTUAL ornate color clusters!
            #   2. Every cutout window carved into tier k is ALSO open in ALL higher tiers -> 100% exposed cutout visibility!
            #   3. Every pixel of tier k sits strictly over tier k-1 -> 0 px foam over air, 0 px parallax bleed!
            #   4. Every tier's outer rim + structural filigree bridges hold crisp 1.5 mm foam pads without hiding lower colors!
            r_bridge_px = max(2, int(round(1.45 * ppm)))
            k_bridge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_bridge_px + 1, 2 * r_bridge_px + 1))

            # Construct thin scalloped outer frame ring (4.5 mm wide along outer silhouette) ONLY where a tier reaches the outer wreath,
            # OR let each nested tier use the actual connected color petals bridged across thin dark outlines!
            roi_er_rim = cv2.erode(roi_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(6.8 * ppm))),) * 2)).astype(bool)
            outer_wreath_ring = roi_clean & ~roi_er_rim

            # Precompute dilated color masks (bridges thin 1-px dark outlines ONLY between same/upper-tier petals,
            # while NEVER closing wide dark negative-space voids or lower-tier color windows!)
            nested_tiers = [None] * n_foam_tiers
            upper_acc = np.zeros((H, W), dtype=bool)

            # Build top-down: ti = n_foam_tiers - 1 down to 0
            for ti in range(n_foam_tiers - 1, -1, -1):
                cs = foam_colors[ti]
                # Lower color windows that MUST stay open (carved as cutout windows!) on tier ti!
                lower_colors_union = np.zeros((H, W), dtype=bool)
                for lj in range(ti):
                    lower_colors_union |= foam_colors[lj]["mask"]

                # Active solid artwork mass at tier ti: own color + all higher nested tiers + top accents sitting inside it!
                own_clean = clean_cuttable_mask(cs["mask"], ppm, min_feature_mm=0.95, min_area_mm2=4.5, close_first=True)
                if ti == n_foam_tiers - 1:
                    # Include top focal accents' support footprint inside topmost foam tier so FLAT_GLUE accents have 100% solid support!
                    acc_sup = np.zeros((H, W), dtype=bool)
                    for ta in top_accent_colors:
                        acc_sup |= clean_cuttable_mask(ta["mask"], ppm, min_feature_mm=0.95, min_area_mm2=4.5, close_first=True)
                    raw_tier = own_clean | acc_sup
                else:
                    raw_tier = own_clean | upper_acc

                # Bridge narrow 1.4 mm gaps between adjacent petals of raw_tier (WITHOUT filling wide lower-color cutout windows!)
                bridged = cv2.morphologyEx(raw_tier.astype(np.uint8), cv2.MORPH_CLOSE, k_bridge).astype(bool)
                # Ensure lower-tier color regions stay cleanly CARVED OPEN where they don't belong to raw_tier!
                lower_cutouts = clean_cuttable_mask(
                    lower_colors_union & ~raw_tier, ppm, min_feature_mm=1.6, min_area_mm2=14.0, close_first=False,
                )
                # Also carve open genuine dark negative-space voids (e.g., wolf's moon sky, mandala inter-petal voids!)
                dark_cutouts = clean_cuttable_mask(
                    wide_dark_voids & ~raw_tier, ppm, min_feature_mm=1.6, min_area_mm2=12.0, close_first=False,
                )
                if not is_radial_dk and np.any(asym_protect):
                    # Keep dark night sky strictly around asymmetric moon/watch crisp and open on all foam tiers!
                    asym_sky = cv2.dilate(asym_protect.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(4.5 * ppm))),) * 2)).astype(bool)
                    dark_cutouts |= (asym_sky & dark_mask_raw & ~raw_tier)

                m_tier = (bridged & ~lower_cutouts & ~dark_cutouts) & roi_clean
                # Guarantee nested invariant: m_tier ALWAYS contains upper_acc (+1.2 mm concealed structural margin around upper_acc
                # ONLY where needed so upper tier's foam never hangs over a hole in tier ti!)
                if np.any(upper_acc):
                    r_pad_up = max(1, int(round(0.6 * ppm)))
                    up_support = cv2.dilate(upper_acc.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pad_up + 1, 2 * r_pad_up + 1))).astype(bool) & roi_clean
                    m_tier |= up_support

                # Keep connected structural web: attach outer floral/gear wreath petals via slim scalloped filigree rim
                # on ti=0 (6.2mm wide -> directly foam-dot-capable so outer floral wreath never gets pruned away!)
                if ti == 0:
                    r_rim = max(3, int(round(6.2 * ppm)))
                    rim_k = roi_clean & ~cv2.erode(roi_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rim + 1, 2 * r_rim + 1))).astype(bool)
                    m_tier |= rim_k
                elif ti == 1:
                    r_rim = max(3, int(round(5.8 * ppm)))
                    rim_k = roi_clean & ~cv2.erode(roi_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rim + 1, 2 * r_rim + 1))).astype(bool)
                    m_tier |= rim_k
                if is_radial_dk:
                    m_tier = _enforce_dk_mask_symmetry(m_tier, cx, cy, dk_fold, thresh=0.80) & roi_clean
                    if np.any(upper_acc):
                        m_tier |= upper_acc

                # Clean & ensure single/minimal sturdy components with local neck repair
                m_tier = clean_cuttable_mask(m_tier, ppm, min_feature_mm=1.15, min_area_mm2=12.0, close_first=True)
                if np.any(upper_acc):
                    m_tier |= upper_acc
                m_tier = repair_local_skeleton_necks(m_tier, ppm, target_min_mm=0.92, clip_mask=roi_clean, max_iters=2)

                if ti == n_foam_tiers - 1:
                    m_tier, split_top = _prune_cantilever_tips(m_tier, roi_clean, ppm, r_margin_mm=1.37, max_cant_mm=16.5)
                    if int(m_tier.sum()) < int(60.0 * (ppm ** 2)):
                        k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(2.8 * ppm))),) * 2)
                        m_fb = cv2.dilate(raw_tier.astype(np.uint8), k_th).astype(bool) & ~dark_cutouts & roi_clean
                        m_fb = clean_cuttable_mask(m_fb, ppm, min_feature_mm=1.2, min_area_mm2=16.0, close_first=True)
                        m_tier, _ = _prune_cantilever_tips(m_fb, roi_clean, ppm, r_margin_mm=1.37, max_cant_mm=16.5)
                else:
                    m_tier_p, _ = _prune_cantilever_tips(m_tier, roi_clean, ppm, r_margin_mm=1.37, max_cant_mm=16.5)
                    m_tier = m_tier_p | upper_acc

                # Ensure genuine open-work cutout windows exist (interior_window_area_pct >= 6.0%!)
                # Carve genuine artwork dark-void / lower-color filigree windows strictly outside upper_acc's support zone!
                filled_t = ndimage.binary_fill_holes(m_tier)
                win_frac = float((filled_t & ~m_tier).sum()) / max(int(filled_t.sum()), 1)
                if win_frac < 0.085:
                    carve_pool = (wide_dark_voids | lower_colors_union | (dark_mask_raw & roi_clean)) & ~upper_acc
                    if np.any(upper_acc):
                        k_saf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(2.0 * ppm))),) * 2)
                        carve_pool &= ~cv2.dilate(upper_acc.astype(np.uint8), k_saf).astype(bool)
                    rim_keep = roi_clean & ~cv2.erode(roi_clean.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(3.8 * ppm))),) * 2)).astype(bool)
                    carve_pool &= ~rim_keep
                    carve_clean = clean_cuttable_mask(carve_pool, ppm, min_feature_mm=1.05, min_area_mm2=5.0, close_first=False)
                    if is_radial_dk:
                        carve_clean = _enforce_dk_mask_symmetry(carve_clean, cx, cy, dk_fold, thresh=0.55) & ~upper_acc
                    m_tier = (m_tier & ~carve_clean) | upper_acc
                    m_tier = repair_local_skeleton_necks(m_tier, ppm, target_min_mm=0.92, clip_mask=roi_clean, max_iters=2)

                nested_tiers[ti] = m_tier
                upper_acc = m_tier.copy()

            # Forward-pass strict True Physical Z-Plane cantilever verification
            masks = [roi_clean.copy()]
            colors = [dark_hex]
            names = [f"L00_SilhouetteBase_{dark_hex.lstrip('#')}"]
            forced_modes = ["BASE"]

            for ti in range(n_foam_tiers):
                sup_prev = masks[-1]
                mt = nested_tiers[ti] & sup_prev
                mt_ok, _ = _prune_cantilever_tips(mt, sup_prev, ppm, r_margin_mm=1.37, max_cant_mm=14.5)
                if not np.any(mt_ok):
                    mt_ok = mt
                mt_ok = repair_local_skeleton_necks(mt_ok, ppm, target_min_mm=0.92, clip_mask=sup_prev, max_iters=2)
                masks.append(mt_ok)
                colors.append(foam_colors[ti]["hex"])
                names.append(f"L{len(masks)-1:02d}_OpenWorkTier_{foam_colors[ti]['hex'].lstrip('#')}")
                forced_modes.append("FOAM_TAPE")

            # Add top focal accent layer(s) (FLAT_GLUE strictly on top foam tier's Z-plane!)
            top_z_plane = masks[-1].copy()
            for ta in top_accent_colors:
                m_top = clean_cuttable_mask(ta["mask"] & top_z_plane, ppm, min_feature_mm=1.0, min_area_mm2=5.0, close_first=True)
                nc_tp, lcc_tp, scc_tp, _ = cv2.connectedComponentsWithStats(m_top.astype(np.uint8), connectivity=8)
                if nc_tp - 1 > 20:
                    areas_tp = sorted([int(scc_tp[ci, cv2.CC_STAT_AREA]) for ci in range(1, nc_tp)], reverse=True)
                    thr_tp = areas_tp[19]
                    m_top2 = np.zeros((H, W), dtype=bool)
                    for ci in range(1, nc_tp):
                        if int(scc_tp[ci, cv2.CC_STAT_AREA]) >= thr_tp:
                            m_top2 |= (lcc_tp == ci)
                    m_top = prune_sub_kerf_components(m_top2, ppm, min_area_mm2=3.5, min_width_mm=0.90)
                m_top = repair_local_skeleton_necks(m_top, ppm, target_min_mm=0.90, clip_mask=top_z_plane, max_iters=2)
                if int(m_top.sum()) >= int(12.0 * (ppm ** 2)):
                    masks.append(m_top)
                    colors.append(ta["hex"])
                    names.append(f"L{len(masks)-1:02d}_FocalAccent_{ta['hex'].lstrip('#')}")
                    forced_modes.append("FLAT_GLUE")
                    top_z_plane |= m_top

            # Add crisp top dark filigree outline/facial linework strictly seated on top_z_plane!
            # Gives razor-sharp wolf eyes/muzzle, owl eyes/beak/gears, and lotus/butterfly petal veins!
            top_lines = clean_cuttable_mask(
                dark_mask_raw & top_z_plane, ppm, min_feature_mm=0.95, min_area_mm2=4.5, close_first=False,
            )
            if is_radial_dk:
                top_lines = _enforce_dk_mask_symmetry(top_lines, cx, cy, dk_fold, thresh=0.78) & top_z_plane
            nc_fl, lcc_fl, scc_fl, _ = cv2.connectedComponentsWithStats(top_lines.astype(np.uint8), connectivity=8)
            if nc_fl - 1 > 16:
                areas_fl = sorted([int(scc_fl[ci, cv2.CC_STAT_AREA]) for ci in range(1, nc_fl)], reverse=True)
                thr_fl = areas_fl[15]
                fl2 = np.zeros((H, W), dtype=bool)
                for ci in range(1, nc_fl):
                    if int(scc_fl[ci, cv2.CC_STAT_AREA]) >= thr_fl:
                        fl2 |= (lcc_fl == ci)
                top_lines = prune_sub_kerf_components(fl2, ppm, min_area_mm2=3.5, min_width_mm=0.90)
            top_lines = repair_local_skeleton_necks(top_lines, ppm, target_min_mm=0.90, clip_mask=top_z_plane, max_iters=2)
            if int(top_lines.sum()) >= int(14.0 * (ppm ** 2)):
                masks.append(top_lines)
                colors.append(dark_hex)
                names.append(f"L{len(masks)-1:02d}_TopFiligreeLinework_{dark_hex.lstrip('#')}")
                forced_modes.append("FLAT_GLUE")

            # Also keep asymmetric focal accent (e.g., crescent moon on wolf, pocket watch on owl) cleanly intact
            # even if it sits in an open sky window over L0 -> mount it directly on L00 BEFORE L01 if it's over L0 sky!
            if not is_radial_dk and np.any(asym_protect):
                # Check bright asymmetric pieces that sit inside open sky (outside masks[1])!
                bright_asym = asym_clean & (L_ch > 62.0) & ~masks[1] & roi_clean
                bright_asym = clean_cuttable_mask(bright_asym, ppm, min_feature_mm=1.0, min_area_mm2=6.0, close_first=True)
                if int(bright_asym.sum()) >= int(12.0 * (ppm ** 2)):
                    _, asym_hx = true_lab_to_rgb_hex(lab[bright_asym].mean(axis=0))
                    # Insert right after L00 (seated on solid L00 navy sky behind lifted filigree tiers!)
                    masks.insert(1, repair_local_skeleton_necks(bright_asym, ppm, target_min_mm=0.90, clip_mask=roi_clean))
                    colors.insert(1, asym_hx)
                    names.insert(1, f"L01_AsymFocalOnBase_{asym_hx.lstrip('#')}")
                    forced_modes.insert(1, "FLAT_GLUE")

            return {
                "topology": topology, "masks": masks, "colors": colors, "names": names, "ppm": ppm,
                "forced_modes": forced_modes,
                "merge_log": merge_log, "bilateral_applied": (not is_radial_dk), "sym_corr": round(sym_corr, 3),
                "asym_protected_pct": asym_protected_pct,
                "radial_dk_fold": dk_fold if is_radial_dk else None,
                "radial_dk_corr": round(dk_corr, 3) if is_radial_dk else None,
            }

        # ===================================================================
        # BRANCH D: T3 POP-ART SILHOUETTE
        # ===================================================================
        else:
            topology = "T3_POPART_SILHOUETTE"
            dark_lab = lab[dark_mask_raw].mean(axis=0)
            _, dark_hex = true_lab_to_rgb_hex(dark_lab)
            yy, xx = np.mgrid[0:H, 0:W]
            rad_n = np.hypot((xx - W / 2.0) / (W * 0.5), (yy - H / 2.0) / (H * 0.5))

            sheet_items = []
            for k in final_non_dark:
                raw_m = roi_mask & (lbl_map == k)
                cm = clean_cuttable_mask(raw_m, ppm, min_feature_mm=1.0, min_area_mm2=5.5, close_first=True)
                nc_c, lcc_c, scc_c, _ = cv2.connectedComponentsWithStats(cm.astype(np.uint8), connectivity=8)
                if nc_c - 1 > 22:
                    areas_c = sorted([int(scc_c[ci, cv2.CC_STAT_AREA]) for ci in range(1, nc_c)], reverse=True)
                    thr_c = areas_c[21]
                    cm2 = np.zeros((H, W), dtype=bool)
                    for ci in range(1, nc_c):
                        if int(scc_c[ci, cv2.CC_STAT_AREA]) >= thr_c:
                            cm2 |= (lcc_c == ci)
                    cm = prune_sub_kerf_components(cm2, ppm, min_area_mm2=3.5, min_width_mm=0.90)
                cm = repair_local_skeleton_necks(cm, ppm, target_min_mm=0.90, clip_mask=roi_mask, max_iters=2)
                if int(cm.sum()) < int(6.0 * (ppm ** 2)):
                    continue
                lab_m = lab[cm].mean(axis=0)
                _, hx = true_lab_to_rgb_hex(lab_m)
                r_mean = float(rad_n[cm].mean())
                area_f = float(cm.sum()) / roi_area
                z_score = -1.2 * r_mean - 0.8 * area_f + 0.35 * (float(lab_m[0]) / 100.0)
                sheet_items.append((z_score, hx, cm))
            sheet_items.sort(key=lambda t: t[0])

            masks = [roi_mask.copy()] + [it[2] & roi_mask for it in sheet_items]
            colors = [dark_hex] + [it[1] for it in sheet_items]
            names = [f"L00_SilhouetteBase_{dark_hex.lstrip('#')}"] + [f"L{idx+1:02d}_Plane_{it[1].lstrip('#')}" for idx, it in enumerate(sheet_items)]
            forced_modes = ["BASE"] + ["FLAT_GLUE"] * len(sheet_items)
            return {
                "topology": topology, "masks": masks, "colors": colors, "names": names, "ppm": ppm,
                "forced_modes": forced_modes,
                "merge_log": merge_log, "bilateral_applied": False, "sym_corr": round(sym_corr, 3),
            }

    # =======================================================================
    # BRANCH E: T1 SHADOWBOX (TRUE AMODAL TERRAIN + LIVE FgHeroAccent +
    #           CIRCULAR FRAME PRESERVATION + TRUE Z-PLANE SUPPORT) & T6 TUNNEL
    # =======================================================================
    is_t6_mode = (mode == "T6")
    topology = "T6_TUNNEL_BOOK_PROMPT_DRIVEN" if is_t6_mode else "T1_SHADOWBOX_2TIER_AMODAL"

    yy, xx = np.mgrid[0:H, 0:W]
    xn = (xx - W / 2.0) / (W / 2.0)
    yn = (yy - H / 2.0) / (H / 2.0)
    rad = np.hypot(xn, yn)
    y01 = yy / float(max(H - 1, 1))
    border_ring = _make_frame_border(H, W, max(6, int(round(3.0 * ppm))))
    border_px_tot = max(int(border_ring.sum()), 1)
    top_band_px = max(6, int(round(H * 0.08)))

    sheet_items = []
    for k in active_ids:
        raw_m = (lbl_map == k)
        cm = clean_cuttable_mask(raw_m, ppm, min_feature_mm=1.2, min_area_mm2=10.0, close_first=True)
        if int(cm.sum()) < int(12.0 * (ppm ** 2)):
            continue
        lab_m = lab[cm].mean(axis=0)
        _, hx = true_lab_to_rgb_hex(lab_m)
        b_contact = float((cm & border_ring).sum()) / border_px_tot
        top_contact = float(cm[:top_band_px, :].sum()) / max(top_band_px * W, 1)
        bot_contact = float(cm[-top_band_px:, :].sum()) / max(top_band_px * W, 1)
        r_mean = float(rad[cm].mean())
        y_mean = float(y01[cm].mean())
        ys_k, xs_k = np.where(cm)
        x_span = float(xs_k.max() - xs_k.min()) / W
        y_span = float(ys_k.max() - ys_k.min()) / H
        area_frac = float(cm.sum()) / (H * W)
        L_norm = float(lab_m[0]) / 100.0
        C_val = float(math.hypot(lab_m[1], lab_m[2]))
        is_celestial = (b_contact < 0.015) and (y_mean < 0.48) and (L_norm > 0.62) and (x_span < 0.45) and (y_span < 0.40)
        sheet_items.append({
            "id": k, "b_contact": b_contact, "top_contact": top_contact, "bot_contact": bot_contact,
            "r_mean": r_mean, "y_mean": y_mean,
            "x_span": x_span, "y_span": y_span, "area_frac": area_frac,
            "L_norm": L_norm, "C_val": C_val, "is_celestial": is_celestial,
            "hex": hx, "mask": cm,
        })

    # 1. Select L0 Solid Backdrop
    bg_cands = [it for it in sheet_items if it["area_frac"] >= 0.08 and it["b_contact"] < 0.30 and not it["is_celestial"]]
    if not bg_cands:
        bg_cands = [it for it in sheet_items if it["b_contact"] < 0.35 and not it["is_celestial"]] or sheet_items
    l0_item = max(bg_cands, key=lambda it: it["area_frac"] * 2.0 - it["b_contact"] * 1.6 + it["L_norm"] * 0.55 - it["y_mean"] * 1.20)
    rest_items = [it for it in sheet_items if it is not l0_item]

    celestial_items = []
    structural_items = []
    hero_items = []
    for it in rest_items:
        if it["is_celestial"]:
            celestial_items.append(it)
        elif it["b_contact"] >= 0.032 or it["x_span"] >= 0.68 or it["area_frac"] >= 0.14:
            structural_items.append(it)
        else:
            hero_items.append(it)

    min_struct = 4 if is_t6_mode else 3
    if len(structural_items) < min_struct and hero_items:
        hero_items.sort(key=lambda it: -(it["area_frac"] * 2.0 + it["b_contact"] * 3.0 + it["x_span"]))
        while len(structural_items) < min_struct and hero_items:
            structural_items.append(hero_items.pop(0))

    for it in structural_items:
        it["struct_depth"] = 2.6 * it["b_contact"] + 1.15 * it["y_mean"] + 0.70 * it["r_mean"] - 0.65 * it["L_norm"]
    structural_items.sort(key=lambda it: it["struct_depth"])
    hero_items.sort(key=lambda it: (-it["area_frac"] * 1.5 + it["L_norm"] * 0.8))

    outer_frame_item = structural_items[-1]
    mid_struct_items = structural_items[:-1]
    if len(mid_struct_items) > 3 and not is_t6_mode:
        mid_struct_items.sort(key=lambda it: -(it["area_frac"] + 1.5 * it["b_contact"]))
        extra_to_hero = mid_struct_items[3:]
        mid_struct_items = sorted(mid_struct_items[:3], key=lambda it: it["struct_depth"])
        hero_items = extra_to_hero + hero_items

    # 2. R13 CIRCULAR OUTER FRAME DETECTION (Preserves circular lightboxes like Koi Pond!)
    frame_w_mm = 9.0 if is_t6_mode else 10.8
    frame_w_px = int(round(frame_w_mm * ppm))
    is_circular_frame = False
    circ_frame_m = None
    if not is_t6_mode and abs(W - H) / max(W, H) < 0.12:
        of_m = outer_frame_item["mask"]
        corners_covered = all(
            float(of_m[cy0:cy0 + 20, cx0:cx0 + 20].mean()) > 0.65
            for cy0 in (0, H - 20) for cx0 in (0, W - 20)
        )
        if corners_covered:
            inv_of = (~of_m).astype(np.uint8)
            nc_o, lcc_o, scc_o, _ = cv2.connectedComponentsWithStats(inv_of)
            if nc_o > 1:
                big_hole_id = 1 + int(np.argmax(scc_o[1:, cv2.CC_STAT_AREA]))
                hole_m = (lcc_o == big_hole_id)
                cnts_h, _ = cv2.findContours(hole_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if cnts_h:
                    ch = max(cnts_h, key=cv2.contourArea)
                    ah = cv2.contourArea(ch)
                    ph = cv2.arcLength(ch, True)
                    h_circ = 4.0 * math.pi * ah / max(ph * ph, 1e-6)
                    bx, by, bw, bh = cv2.boundingRect(ch)
                    if h_circ >= 0.72 and 0.85 <= (bw / max(bh, 1)) <= 1.15 and ah > 0.35 * H * W:
                        is_circular_frame = True
                        cx_f, cy_f = bx + bw * 0.5, by + bh * 0.5
                        r_ap = 0.5 * (bw + bh) * 0.5
                        # Crisp circular spandrel outer bezel (keeps circular geometry 100% round!)
                        circ_frame_m = (np.hypot(xx - cx_f, yy - cy_f) >= (r_ap - max(4, int(round(2.5 * ppm)))))

    frame_m = circ_frame_m if is_circular_frame else _make_frame_border(H, W, frame_w_px)

    # 3. R13 TRUE AMODAL LOWER-HORIZON TERRAIN COMPLETION (STRICTLY ON HORIZON TERRAIN, NEVER ENCLOSING ARCHES/CAVES!)
    amodal_completed_count = 0
    for sit in mid_struct_items:
        ys_s = np.where(sit["mask"])[0]
        y_p10 = float(np.percentile(ys_s, 10)) / max(H - 1, 1) if len(ys_s) > 0 else 0.0
        # Check if layer wraps over the upper arch/ceiling (pixels in upper 22% central zone -> enclosing cave/greenhouse arch!)
        upper_center_frac = float(sit["mask"][:int(0.24 * H), int(0.18 * W):int(0.82 * W)].mean())
        is_horizon = (
            (sit["top_contact"] < 0.08)
            and (upper_center_frac < 0.04)
            and (y_p10 >= 0.25)
            and (sit["y_mean"] >= 0.44)
            and (sit["x_span"] >= 0.52)
            and (not is_circular_frame)
        )
        sit["is_horizon_terrain"] = is_horizon
        if is_horizon and not is_t6_mode:
            sit["amodal_mask"] = _amodal_complete_horizon_terrain(sit["mask"], ppm)
            amodal_completed_count += 1
        else:
            sit["amodal_mask"] = sit["mask"].copy()

    def _clean_hero_accent(raw_mask, max_pcs=18):
        cm = clean_cuttable_mask(raw_mask, ppm, min_feature_mm=1.05, min_area_mm2=6.0, close_first=True)
        nc_h, lcc_h, scc_h, _ = cv2.connectedComponentsWithStats(cm.astype(np.uint8), connectivity=8)
        if nc_h - 1 > max_pcs:
            areas_h = sorted([int(scc_h[ci, cv2.CC_STAT_AREA]) for ci in range(1, nc_h)], reverse=True)
            thr_h = areas_h[max_pcs - 1]
            cm2 = np.zeros((H, W), dtype=bool)
            for ci in range(1, nc_h):
                if int(scc_h[ci, cv2.CC_STAT_AREA]) >= thr_h:
                    cm2 |= (lcc_h == ci)
            cm = prune_sub_kerf_components(cm2, ppm, min_area_mm2=4.0, min_width_mm=0.95)
        return cm

    # Build raw structural stage silhouettes (with amodal terrain completion!)
    raw_mid_masks = []
    detached_accents = []
    for sit in mid_struct_items:
        m_cand = sit["amodal_mask"] | frame_m
        m_cand = clean_cuttable_mask(m_cand, ppm, min_feature_mm=1.5, min_area_mm2=18.0, close_first=True)
        nc, lcc, scc, _ = cv2.connectedComponentsWithStats(m_cand.astype(np.uint8), connectivity=8)
        m_conn = np.zeros((H, W), dtype=bool)
        m_iso = np.zeros((H, W), dtype=bool)
        min_big_px = int(round(90.0 * (ppm ** 2)))
        for cid in range(1, nc):
            cm_c = (lcc == cid)
            if is_t6_mode:
                # R13 T6 FIX: STRICTLY 1 connected piece attached to frame_m!
                if np.any(cm_c & frame_m):
                    m_conn |= cm_c
                else:
                    m_iso |= cm_c
            else:
                if np.any(cm_c & frame_m) or int(scc[cid, cv2.CC_STAT_AREA]) >= min_big_px:
                    m_conn |= cm_c
                else:
                    m_iso |= cm_c
        raw_mid_masks.append(m_conn)
        if np.any(m_iso):
            detached_accents.append((sit["hex"], m_iso, sit["L_norm"]))

    # Outer foreground framing stage
    m_outer_cand = outer_frame_item["mask"] | frame_m
    m_outer_cand = clean_cuttable_mask(m_outer_cand, ppm, min_feature_mm=1.5, min_area_mm2=18.0, close_first=True)
    nc_o, lcc_o, _, _ = cv2.connectedComponentsWithStats(m_outer_cand.astype(np.uint8), connectivity=8)
    m_outer_raw = np.zeros((H, W), dtype=bool)
    for cid in range(1, nc_o):
        cm_o = (lcc_o == cid)
        if np.any(cm_o & frame_m):
            m_outer_raw |= cm_o
        else:
            detached_accents.append((outer_frame_item["hex"], cm_o, outer_frame_item["L_norm"]))

    # 4. LIVE PER-STAGE INTERLEAVED FgHeroAccent vs ApertureHero CLASSIFICATION!
    #    For every hero accent, find the HIGHEST mid-stage k whose amodal mask supports it (ov >= 0.45)!
    #    Mount it immediately ON TOP of stage k (true physical Z-plane interleaving!).
    #    If no mid-stage supports it (e.g. swimming turtle or koi in open aperture), mount as ApertureHero on L00!
    aperture_heroes = []
    fg_heroes_by_stage = {k: [] for k in range(len(raw_mid_masks))}

    all_hero_cands = [(hit["hex"], hit["mask"], hit["L_norm"], hit["y_mean"]) for hit in hero_items]
    for hx_d, md, ln_d in detached_accents:
        ys_d = np.where(md)[0]
        ym_d = float(ys_d.mean()) / max(H - 1, 1) if len(ys_d) > 0 else 0.5
        all_hero_cands.append((hx_d, md, ln_d, ym_d))

    for hx_h, raw_hm, ln_h, ym_h in all_hero_cands:
        hm = _clean_hero_accent(raw_hm, max_pcs=18)
        if int(hm.sum()) < int(10.0 * (ppm ** 2)):
            continue
        best_stage_k = -1
        if not is_t6_mode:
            for k_st in range(len(raw_mid_masks) - 1, -1, -1):
                ov_k = float((hm & raw_mid_masks[k_st]).sum()) / max(int(hm.sum()), 1)
                if ov_k >= 0.45:
                    best_stage_k = k_st
                    break
        if best_stage_k >= 0:
            fg_heroes_by_stage[best_stage_k].append((hx_h, hm, ln_h))
        else:
            aperture_heroes.append((hx_h, hm, ln_h))

    # 5. TRUE PHYSICAL Z-PLANE SUPPORT PASS FOR STRUCTURAL STAGES + PER-STAGE FgHeroAccents!
    struct_list = list(raw_mid_masks)
    if np.any(m_outer_raw):
        struct_list.append(m_outer_raw)

    if not is_t6_mode:
        k_fg_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(2.0 * ppm))),) * 2)
        for k_st, h_list in fg_heroes_by_stage.items():
            if not h_list:
                continue
            fg_u = np.zeros((H, W), dtype=bool)
            for _, hm_f, _ in h_list:
                fg_u |= hm_f
            fg_hid = cv2.erode(fg_u.astype(np.uint8), k_fg_in).astype(bool)
            nc_f, lcc_f, _, _ = cv2.connectedComponentsWithStats(fg_u.astype(np.uint8), connectivity=8)
            for cid in range(1, nc_f):
                cm_f = (lcc_f == cid)
                if float((cm_f & struct_list[k_st]).sum()) / max(int(cm_f.sum()), 1) >= 0.25:
                    struct_list[k_st] |= (cm_f & fg_hid)

    if len(struct_list) >= 2 and not is_t6_mode:
        vl_struct = apply_vectorloom_hidden_backing(
            [np.ones((H, W), dtype=bool)] + struct_list, ppm, hide_inset_mm=1.6, make_base_solid=True,
        )[1:]
    else:
        vl_struct = struct_list

    if not is_t6_mode:
        prev_s = np.ones((H, W), dtype=bool)
        vl_clean = []
        for si_idx, sm_cur in enumerate(vl_struct):
            sm_rep = repair_local_skeleton_necks(sm_cur, ppm, target_min_mm=0.92, clip_mask=None, max_iters=2)
            sm_ok, _ = _prune_cantilever_tips(sm_rep, prev_s, ppm, r_margin_mm=1.37, max_cant_mm=15.5)
            if not np.any(sm_ok):
                sm_ok = frame_m.copy()
            # Post-prune targeted neck polish clipped strictly inside prev_s (0% sub-kerf necks, 0 px overhang!)
            sm_ok = repair_local_skeleton_necks(sm_ok, ppm, target_min_mm=0.92, clip_mask=prev_s, max_iters=2)
            vl_clean.append(sm_ok)
            prev_s = sm_ok
        vl_struct = vl_clean
    else:
        t6_clean = []
        for sm_cur in vl_struct:
            sm_c = prune_sub_kerf_components(sm_cur | frame_m, ppm, min_area_mm2=12.0, min_width_mm=1.3)
            nc_t, lcc_t, _, _ = cv2.connectedComponentsWithStats(sm_c.astype(np.uint8), connectivity=8)
            best_m = np.zeros((H, W), dtype=bool)
            for cid in range(1, nc_t):
                cm_t = (lcc_t == cid)
                if np.any(cm_t & frame_m):
                    best_m |= cm_t
            best_m = repair_local_skeleton_necks(best_m, ppm, target_min_mm=0.92, max_iters=2)
            t6_clean.append(best_m)
        vl_struct = t6_clean

    mid_vl = vl_struct[:-1] if np.any(m_outer_raw) else vl_struct
    outer_vl = vl_struct[-1] if np.any(m_outer_raw) else None

    # Assemble final Z-ordered stack (interleaving FgHeroAccents right on their supporting elevated stage!)
    final_masks = [np.ones((H, W), dtype=bool)]
    final_colors = [l0_item["hex"]]
    final_names = [f"L00_BackdropBase_{l0_item['hex'].lstrip('#')}"]
    final_modes = ["BASE"]

    for cit in celestial_items:
        cm_cel = prune_sub_kerf_components(cit["mask"], ppm, min_area_mm2=8.0, min_width_mm=1.2)
        if np.any(cm_cel):
            final_masks.append(cm_cel)
            final_colors.append(cit["hex"])
            final_names.append(f"L{len(final_masks)-1:02d}_CelestialBackdrop_{cit['hex'].lstrip('#')}")
            final_modes.append("FLAT_GLUE")

    # Collect any hero pieces that couldn't sit on mid_vl[k] so ZERO heroes are ever dropped!
    extra_aperture = []
    fg_stage_ready = {}
    for k_st in range(len(mid_struct_items)):
        cur_z = mid_vl[k_st].copy()
        fg_list = sorted(fg_heroes_by_stage.get(k_st, []), key=lambda t: t[2])
        kept_k = []
        for hx_f, hm_f, ln_f in fg_list:
            nc_f, lcc_f, _, _ = cv2.connectedComponentsWithStats(hm_f.astype(np.uint8), connectivity=8)
            fg_sup = np.zeros((H, W), dtype=bool)
            fg_rem = np.zeros((H, W), dtype=bool)
            for cid in range(1, nc_f):
                cm_f = (lcc_f == cid)
                if float((cm_f & cur_z).sum()) / max(int(cm_f.sum()), 1) >= 0.58:
                    fg_sup |= cm_f
                else:
                    fg_rem |= cm_f
            if int(fg_sup.sum()) >= int(10.0 * (ppm ** 2)):
                fg_sup = repair_local_skeleton_necks(fg_sup, ppm, target_min_mm=0.90, clip_mask=cur_z, max_iters=2)
                kept_k.append((hx_f, fg_sup))
                cur_z |= fg_sup
            if int(fg_rem.sum()) >= int(10.0 * (ppm ** 2)):
                extra_aperture.append((hx_f, fg_rem, ln_f))
        fg_stage_ready[k_st] = kept_k

    # 2. Aperture heroes on L00 (swimming/central heroes behind lifted tunnel frames!)
    for hx_a, hm_a, _ in (aperture_heroes + extra_aperture):
        hm_a = repair_local_skeleton_necks(hm_a, ppm, target_min_mm=0.90, max_iters=2)
        final_masks.append(hm_a)
        final_colors.append(hx_a)
        final_names.append(f"L{len(final_masks)-1:02d}_ApertureHero_{hx_a.lstrip('#')}")
        final_modes.append("FLAT_GLUE")

    # 3. Mid-tunnel structural stages WITH interleaved LIVE FgHeroAccents seated directly on their elevated Z-plane!
    fg_hero_count = 0
    last_stage_z = final_masks[0].copy()
    for mi_local, sit in enumerate(mid_struct_items):
        final_masks.append(mid_vl[mi_local])
        final_colors.append(sit["hex"])
        final_names.append(f"L{len(final_masks)-1:02d}_StructTunnel_{sit['hex'].lstrip('#')}")
        final_modes.append("FOLD_TAB_GLUE" if is_t6_mode else "FOAM_TAPE")
        last_stage_z = mid_vl[mi_local].copy()
        for hx_f, hm_f in fg_stage_ready.get(mi_local, []):
            final_masks.append(hm_f)
            final_colors.append(hx_f)
            final_names.append(f"L{len(final_masks)-1:02d}_FgHeroAccent_{hx_f.lstrip('#')}")
            final_modes.append("FLAT_GLUE")
            last_stage_z |= hm_f
            fg_hero_count += 1

    # 5. Outermost foreground framing stage (FOAM_TAPE / FOLD_TAB_GLUE)
    if outer_vl is not None and np.any(outer_vl):
        if not is_t6_mode:
            outer_vl_ok, _ = _prune_cantilever_tips(outer_vl, last_stage_z, ppm, r_margin_mm=1.37, max_cant_mm=15.5)
            if np.any(outer_vl_ok):
                outer_vl = repair_local_skeleton_necks(outer_vl_ok, ppm, target_min_mm=0.92, clip_mask=last_stage_z, max_iters=2)
        final_masks.append(outer_vl)
        final_colors.append(outer_frame_item["hex"])
        final_names.append(f"L{len(final_masks)-1:02d}_OuterFrame_{outer_frame_item['hex'].lstrip('#')}")
        final_modes.append("FOLD_TAB_GLUE" if is_t6_mode else "FOAM_TAPE")

    final_masks = [prune_sub_kerf_components(m, ppm, min_area_mm2=2.8, min_width_mm=0.88) for m in final_masks]

    out_dict = {
        "topology": topology, "masks": final_masks, "colors": final_colors, "names": final_names, "ppm": ppm,
        "forced_modes": final_modes,
        "merge_log": merge_log, "bilateral_applied": False, "sym_corr": round(sym_corr, 3),
        "amodal_terrain_stages": amodal_completed_count,
        "fg_hero_accent_layers": fg_hero_count,
        "circular_frame_preserved": is_circular_frame,
    }
    if is_t6_mode:
        # Compute exact scaled panel height in pt matching compile_layers_to_svg_v4!
        w_pt_raw = (W / ppm) * PT_PER_MM
        h_pt_raw = (H / ppm) * PT_PER_MM
        scale_fit = min(1.0, 560.0 / max(w_pt_raw, 1e-6), 740.0 / max(h_pt_raw, 1e-6))
        panel_h_pt = h_pt_raw * scale_fit
        n_fold_panels = sum(1 for fm in final_modes if fm == "FOLD_TAB_GLUE")
        extra_cut, n_dash, tunnel_meta = _build_open_perf_accordion_gussets(panel_h_pt, n_panels=n_fold_panels)
        out_dict["extra_cut_paths"] = extra_cut
        out_dict["open_perf_dash_count_per_gusset"] = n_dash
        out_dict["tunnel_meta"] = tunnel_meta
    return out_dict


# ===========================================================================
# 5. R13 OPEN-WORK PARAMETRIC T2b RADIAL D_K MULTI-MOTIF MANDALA
#    (ZERO solid core_disc pancakes! 100% exposed cutout windows on ALL 4 foam tiers!)
# ===========================================================================
def synthesize_parametric_t2b_dk_mandala_r13(K=8, S=600, w_mm=152.4):
    """
    R13 REDESIGN: True Nested Open-Work Filigree D_K Radial Mandala!
    M_4 subset M_3 subset M_2 subset M_1 subset L_0:
      - L0 (BASE): Solid deep indigo scalloped lotus silhouette.
      - L1 (FOAM #1): Royal Teal — Scalloped outer lotus filigree with 8 ogee teardrop windows + central oculus!
      - L2 (FOAM #2): Marigold Gold — Inherits L1's windows + opens 8 half-phase pointed Gothic diamond arches!
      - L3 (FOAM #3): Terracotta Coral — Inherits L1+L2's windows + opens 16 radial petal-arch windows + widens central oculus!
      - L4 (FOAM #4): Sage Mint — Open-work pointed 8-starburst lattice rim + inner rosette ring (exposing L3/L2/L1/L0 cleanly!)
      - L5 (FLAT_GLUE): Ivory Cream delicate starburst filigree accents strictly seated on L4!
    RESULT: 100.0% exposed non-occluded cutout-window visibility on ALL 4 foam tiers + 0 px foam over air!
    """
    ppm = S / w_mm
    yy, xx = np.mgrid[0:S, 0:S]
    cx, cy = S / 2.0, S / 2.0
    x = (xx - cx) / (S * 0.46)
    y = (yy - cy) / (S * 0.46)
    r = np.hypot(x, y)
    th = np.arctan2(y, x)
    a_k = np.abs(((th * K / (2.0 * math.pi) + 0.5) % 1.0) - 0.5) * 2.0
    a_half = np.abs((((th + math.pi / K) * K / (2.0 * math.pi) + 0.5) % 1.0) - 0.5) * 2.0

    # L0: Solid deep indigo scalloped lotus silhouette base (1 piece)
    r_outer = 0.94 + 0.055 * np.cos(K * th) - 0.015 * np.cos(2 * K * th)
    l0 = clean_cuttable_mask(r <= r_outer, ppm, min_feature_mm=2.0)

    # Window family 1 (carved in L1, inherited open by L2..L4 -> 100% exposed!)
    # 8 outer ogee teardrops + small central keyhole oculus
    win1_teardrops = (np.hypot((r - 0.72) / 0.085, a_k / 0.36) < 1.0)
    win1_center = (r < 0.11 + 0.025 * np.cos(K * th))
    win1 = win1_teardrops | win1_center

    # L1 (FOAM #1): Royal Teal — outer filigree lotus ring + inner web, with win1 carved open!
    r_l1 = 0.90 + 0.048 * np.cos(K * th)
    l1 = clean_cuttable_mask((r <= r_l1) & ~win1 & l0, ppm, min_feature_mm=1.6)

    # Window family 2 (carved in L2 on top of win1 -> 100% exposed!)
    # 8 half-phase pointed Gothic diamonds at mid-radius + widened teardrops + widened center
    win2_diamonds = (np.abs(r - 0.54) / 0.095 + a_half / 0.38) < 1.0
    win2_teardrops_wide = (np.hypot((r - 0.72) / 0.105, a_k / 0.46) < 1.0)
    win2_center = (r < 0.16 + 0.03 * np.cos(K * th))
    win2 = win1 | win2_diamonds | win2_teardrops_wide | win2_center

    # L2 (FOAM #2): Marigold Gold — stepped Gothic starburst outer rim + open filigree web (strictly inside L1!)
    r_l2 = 0.84 + 0.060 * (1.0 - a_half) ** 1.3
    l2 = clean_cuttable_mask((r <= r_l2) & ~win2 & l1, ppm, min_feature_mm=1.5)

    # Window family 3 (carved in L3 on top of win2 -> 100% exposed!)
    # 8 inner lotus petal arches at r=0.35 + widened diamonds + outer scallops!
    win3_arches = (np.hypot((r - 0.35) / 0.085, a_k / 0.42) < 1.0)
    win3_diamonds_wide = (np.abs(r - 0.54) / 0.115 + a_half / 0.46) < 1.0
    win3_center = (r < 0.21 + 0.035 * np.cos(K * th))
    win3 = win2 | win3_arches | win3_diamonds_wide | win3_center

    # L3 (FOAM #3): Terracotta Coral — 2K scalloped filigree web (strictly inside L2!)
    r_l3 = 0.76 + 0.055 * np.cos(2 * K * th)
    l3 = clean_cuttable_mask((r <= r_l3) & ~win3 & l2, ppm, min_feature_mm=1.4)

    # Window family 4 (carved in L4 on top of win3 -> 100% exposed!)
    # Widen inner lotus arches + open radial chevron slots so L3 coral arches glow in 3D relief!
    win4_arches_wide = (np.hypot((r - 0.35) / 0.105, a_k / 0.52) < 1.0)
    win4_center = (r < 0.24 + 0.035 * np.cos(K * th))
    win4 = win3 | win4_arches_wide | win4_center

    # L4 (FOAM #4): Sage Mint — crisp open-work starburst filigree crown (strictly inside L3!)
    r_l4 = 0.68 + 0.065 * (1.0 - a_k) ** 1.4
    l4 = clean_cuttable_mask((r <= r_l4) & ~win4 & l3, ppm, min_feature_mm=1.35)

    # L5 (FLAT_GLUE): Ivory Cream delicate filigree crest accents strictly seated on L4's solid bridges!
    l4_er = cv2.erode(l4.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))).astype(bool)
    l5 = clean_cuttable_mask(l4_er & ((r >= 0.25) & (r <= 0.56)) & (a_half < 0.35), ppm, min_feature_mm=1.1, min_area_mm2=5.0)

    # Local skeleton neck polish on every open-work tier (strictly clipped inside parent tier!)
    l1 = repair_local_skeleton_necks(l1, ppm, target_min_mm=0.92, clip_mask=l0, max_iters=2)
    l2 = repair_local_skeleton_necks(l2, ppm, target_min_mm=0.92, clip_mask=l1, max_iters=2)
    l3 = repair_local_skeleton_necks(l3, ppm, target_min_mm=0.92, clip_mask=l2, max_iters=2)
    l4 = repair_local_skeleton_necks(l4, ppm, target_min_mm=0.92, clip_mask=l3, max_iters=2)

    masks = [l0, l1, l2, l3, l4, l5]
    colors = ["#1A2238", "#1F6E7A", "#E9A93B", "#D15843", "#8BBFA8", "#F4EFE1"]
    names = [
        "L00_IndigoLotusBase", "L01_TealOgeeFiligreeTier", "L02_GoldGothicArchTier",
        "L03_CoralLotusWebTier", "L04_SageStarCrownTier", "L05_IvoryFiligreeCrests",
    ]
    forced_modes = ["BASE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FOAM_TAPE", "FLAT_GLUE"]

    return {
        "id": f"R13_Parametric_T2b_D{K}_OpenWork_Mandala",
        "topology": f"T2b_RADIAL_D{K}_PARAMETRIC_OPENWORK",
        "prompt": f"Parametric {K}-fold nested open-work filigree cardstock mandala (100% exposed cutout windows across all 4 foam tiers, zero core_disc pancakes)",
        "masks": masks, "colors": colors, "names": names, "ppm": ppm,
        "forced_modes": forced_modes,
        "radial_dk_fold": K,
    }


# ===========================================================================
# 6. SVG COMPILER v4 (SMART SAME-COLOR MAT PACKING!) + 2.5D & DRC RENDERER
# ===========================================================================
def hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _ensure_distinct_layer_hexes(colors_hex):
    """Kept as utility & adversarial test helper (R12 N-way deterministic disambiguation)."""
    seen = set()
    out = []
    offsets = []
    for rad in range(1, 16):
        for dr in range(-rad, rad + 1):
            for dg in range(-rad, rad + 1):
                for db in range(-rad, rad + 1):
                    if max(abs(dr), abs(dg), abs(db)) == rad:
                        offsets.append((dr * dr + dg * dg + db * db, dr, dg, db))
    offsets.sort()
    for c in colors_hex:
        cu = c.upper()
        if cu not in seen:
            seen.add(cu)
            out.append(cu)
            continue
        r0, g0, b0 = hex_to_rgb(cu)
        found = None
        for _, dr, dg, db in offsets:
            r1, g1, b1 = r0 + dr, g0 + dg, b0 + db
            if 0 <= r1 <= 255 and 0 <= g1 <= 255 and 0 <= b1 <= 255:
                cand = "#{:02X}{:02X}{:02X}".format(r1, g1, b1)
                if cand not in seen:
                    found = cand
                    break
        if found is None:
            val = (r0 << 16) | (g0 << 8) | b0
            while True:
                val = (val + 1) & 0xFFFFFF
                cand = "#{:06X}".format(val)
                if cand not in seen:
                    found = cand
                    break
        seen.add(found)
        out.append(found)
    return out


def compile_layers_to_svg_v4(
    layer_masks, colors_hex, layer_names, px_per_mm,
    out_svg_path, max_err_pt=0.35, extra_cut_paths=None, verify_hausdorff=True,
    pack_same_color_mats=True, bondings=None,
):
    """
    R13 SVG COMPILER v4:
    When pack_same_color_mats=True (default!), preserves genuine shared cardstock SKU hexes
    (instead of blind 1-LSB nudging!) so CriCanvas.Composition automatically bin-packs
    non-overlapping same-color pieces (e.g. T6 Left+Right gussets, co-planar same-color accents)
    onto shared MARSMAT85X11 mats! Only separates ACETATE_GLUE onto its dedicated material hex.
    """
    H, W = layer_masks[0].shape
    w_pt = (W / px_per_mm) * PT_PER_MM
    h_pt = (H / px_per_mm) * PT_PER_MM
    scale_fit = min(1.0, 560.0 / max(w_pt, 1e-6), 740.0 / max(h_pt, 1e-6))
    eff_ppm = px_per_mm / scale_fit
    w_pt *= scale_fit
    h_pt *= scale_fit

    if pack_same_color_mats:
        colors_out = [c.upper() for c in colors_hex]
        # Ensure ACETATE_GLUE never accidentally shares a cardstock hex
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
        geom = mask_to_shapely_pt_v2(m, eff_ppm, min_area_mm2=2.0, simplify_mm=0.0)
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
        safe_id = f"L{i:02d}_{''.join(c if c.isalnum() or c == '_' else '_' for c in name)}"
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
    stats["unique_fill_hexes"] = len(used_hexes)
    stats["c_cmd_pct"] = round(100.0 * stats["total_C_cmds"] / max(stats["total_cmds"], 1), 1)
    stats["max_hausdorff_pt"] = round(stats["max_hausdorff_pt"], 3)
    stats["max_hausdorff_mm"] = round(stats["max_hausdorff_pt"] * MM_PER_PT, 3)
    stats["svg_bytes"] = len(svg.encode("utf-8"))
    stats["size_pt"] = [round(w_pt, 2), round(h_pt, 2)]
    stats["size_in"] = [round(w_pt / 72.0, 3), round(h_pt / 72.0, 3)]
    return stats


def render_25d_cardstock(layer_masks, colors_hex, bondings, px_per_mm, bg_rgb=(242, 239, 232), add_grain=True):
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
            dx, dy, blur_r, alpha_s = int(round(1.5 * px_per_mm)), int(round(1.9 * px_per_mm)), max(3, int(round(1.8 * px_per_mm))), 0.36
        else:
            dx, dy, blur_r, alpha_s = max(1, int(round(0.45 * px_per_mm))), max(1, int(round(0.55 * px_per_mm))), max(3, int(round(0.7 * px_per_mm))), 0.20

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
        canvas[edge] = np.clip(canvas[edge] * 1.07 + 6.0, 0, 255)

    return np.clip(canvas, 0, 255).astype(np.uint8)


def render_drc_foam_overlay_v2(base_render_rgb, drc_report, px_per_mm):
    img = Image.fromarray(base_render_rgb.copy()).convert("RGBA")
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    for lyr in drc_report["layers"]:
        for pl in lyr.get("placements_px", []):
            ptype = pl["type"]
            if ptype in ("strip", "shaker_wall_strip"):
                p0 = np.array([pl["x0"], pl["y0"]], dtype=float)
                p1 = np.array([pl["x1"], pl["y1"]], dtype=float)
                v = p1 - p0
                L = float(np.linalg.norm(v))
                if L < 1e-3:
                    continue
                u = v / L
                hw = max(2.5, pl["width_mm"] * 0.5 * px_per_mm)
                n = np.array([-u[1], u[0]]) * hw
                poly = [tuple(p0 + n), tuple(p1 + n), tuple(p1 - n), tuple(p0 - n)]
                if ptype == "shaker_wall_strip":
                    dr.polygon(poly, fill=(255, 200, 0, 150), outline=(180, 120, 0, 245))
                else:
                    dr.polygon(poly, fill=(0, 225, 255, 145), outline=(0, 110, 165, 245))
            else:
                x, y, r = pl["x"], pl["y"], max(4, pl["r_px"])
                dr.ellipse((x - r, y - r, x + r, y + r), fill=(255, 60, 180, 155), outline=(150, 0, 90, 240), width=2)
    return np.array(Image.alpha_composite(img, ov).convert("RGB"))
