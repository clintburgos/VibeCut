"""Audit and structurally harden multi-layer cardstock stacks against Cricut mat-peel neck fractures and ghost layers."""
import math
import re
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from contracts import (
    CONTOUR_MATTE_MIN_PEEL_NECK_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    MM_PER_PT,
    PT_PER_MM,
    VALID_STYLE_PROFILES,
)

from .audit_manufacturing_v7 import (  # noqa: E402
    IDENTITY_MAT,
    collect_svg_cut_and_pen_groups,
    parse_svg_len_pt,
    parse_svg_viewbox,
    sample_svg_path_rings,
)
from .geom_ops import _keep_largest_cc  # noqa: E402


_OPEN_GAP_TOL_MM = 0.10
_OPEN_GAP_TOL_PT = _OPEN_GAP_TOL_MM * PT_PER_MM
_parse_svg_len_pt = parse_svg_len_pt


def _parse_svg_subpaths_float(d_str, sx, sy, mat=IDENTITY_MAT):
    """Parse closed SVG path subpaths (with optional affine transform) into scaled float64 polygon arrays."""
    polys = []
    for pts, closed in sample_svg_path_rings(d_str or "", mat=mat, cubic_steps=4, quad_steps=4):
        if len(pts) < 3:
            continue
        if (not closed) and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) > _OPEN_GAP_TOL_PT:
            continue
        polys.append(np.array([[x * sx, y * sy] for x, y in pts], dtype=np.float64))
    return polys


def _preparse_paths_rings_pt(paths, pt_to_mm=MM_PER_PT):
    """Tokenize and sample all SVG paths in a cut group once into closed pt-coordinate float64 rings plus open-subpath count."""
    open_cnt = 0
    total_closed = 0
    preparsed = []
    for item in paths:
        p, p_mat = item if isinstance(item, tuple) else (item, IDENTITY_MAT)
        fill_rule = p.attrib.get("fill-rule", "nonzero").strip().lower()
        pt_polys = []
        for pts, closed in sample_svg_path_rings(p.attrib.get("d", "") or "", mat=p_mat, cubic_steps=4, quad_steps=4):
            if len(pts) < 2:
                continue
            if len(pts) == 2:
                if math.hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]) * pt_to_mm > 1e-6:
                    open_cnt += 1
                continue
            gap_pt = math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1])
            if (not closed) and gap_pt * pt_to_mm > _OPEN_GAP_TOL_MM:
                open_cnt += 1
            if (not closed) and gap_pt > _OPEN_GAP_TOL_PT:
                continue
            pt_polys.append(np.asarray(pts, dtype=np.float64))
            total_closed += 1
        preparsed.append((fill_rule, pt_polys))
    return open_cnt, total_closed, preparsed


def _count_open_cut_subpaths_mm(paths, pt_to_mm=MM_PER_PT):
    """Count open/unclosed cut subpaths (>0.10mm endpoint gap) and degenerate 2-vertex cut slits."""
    open_cnt, _, _ = _preparse_paths_rings_pt(paths, pt_to_mm=pt_to_mm)
    return open_cnt


def _parse_svg_subpaths(d_str, sx, sy, mat=IDENTITY_MAT):
    """Parse SVG path d-string (with optional affine transform) into scaled integer polygon arrays."""
    return [np.rint(p).astype(np.int32) for p in _parse_svg_subpaths_float(d_str, sx, sy, mat=mat)]


def _extract_vector_exteriors_mm(paths, pt_to_mm=MM_PER_PT, preparsed_pt=None):
    """Extract exact vector-level disjoint exterior cut-loop Shapely polygons in millimeters."""
    from shapely.geometry import Polygon as _ShPoly

    ext_polys = []
    if preparsed_pt is not None:
        poly_groups = [(fr, [arr * float(pt_to_mm) for arr in pt_polys]) for fr, pt_polys in preparsed_pt]
    else:
        poly_groups = []
        for item in paths:
            p, mat = item if isinstance(item, tuple) else (item, IDENTITY_MAT)
            fr = p.attrib.get("fill-rule", "nonzero").strip().lower()
            poly_groups.append((fr, _parse_svg_subpaths_float(p.attrib.get("d", ""), pt_to_mm, pt_to_mm, mat=mat)))

    for _fill_rule, polys_mm in poly_groups:
        if not polys_mm:
            continue
        rings = []
        for pts in polys_mm:
            s_area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
            if abs(s_area) < 1e-4:
                continue
            try:
                sp = _ShPoly(pts)
                if not sp.is_valid:
                    sp = sp.buffer(0)
                if sp.is_empty:
                    continue
            except Exception:
                continue
            rings.append((s_area, sp))
        if not rings:
            continue
        # Physical drag-blade cut parity: Cricut physically cuts EVERY closed subpath contour regardless of
        # fill-rule="nonzero" vs "evenodd", so odd nesting depth is always a severed hole and even depth (0, 2, ...)
        # is a solid exterior shell (including detached islands inside holes).
        for idx_r, (_, sp) in enumerate(rings):
            pt = sp.representative_point()
            depth = sum(1 for j, (_, o) in enumerate(rings) if j != idx_r and o.area > sp.area and o.contains(pt))
            if depth % 2 == 0:
                ext_polys.append(sp)
    return ext_polys


def _count_vector_exteriors_mm(paths, pt_to_mm=MM_PER_PT):
    """Count exact vector-level disjoint exterior cut loops and tiny (<1.0mm^2) confetti crumbs."""
    ext_polys = _extract_vector_exteriors_mm(paths, pt_to_mm=pt_to_mm)
    tiny_crumbs = sum(1 for sp in ext_polys if float(sp.area) < 1.0)
    return len(ext_polys), tiny_crumbs


def _rasterize_geom_mm(geom, H, W, mm_to_px_x, mm_to_px_y):
    """Rasterize a mm-coordinate Shapely Polygon/MultiPolygon onto (H, W), preserving sub-pixel crumbs via bbox."""
    out = np.zeros((H, W), dtype=np.uint8)
    geoms = (
        [geom]
        if geom.geom_type == "Polygon"
        else [g for g in getattr(geom, "geoms", ()) if g.geom_type == "Polygon"]
    )
    for g in geoms:
        coords = np.asarray(g.exterior.coords, dtype=np.float64)
        if len(coords) < 3:
            continue
        pts = np.column_stack([
            np.clip(np.rint(coords[:, 0] * mm_to_px_x), 0, W - 1),
            np.clip(np.rint(coords[:, 1] * mm_to_px_y), 0, H - 1),
        ]).astype(np.int32)
        cv2.fillPoly(out, [pts], 1)
    if not out.any():
        minx, miny, maxx, maxy = geom.bounds
        x0 = max(0, min(W - 1, int(np.floor(minx * mm_to_px_x))))
        x1 = max(x0, min(W - 1, int(np.ceil(maxx * mm_to_px_x))))
        y0 = max(0, min(H - 1, int(np.floor(miny * mm_to_px_y))))
        y1 = max(y0, min(H - 1, int(np.ceil(maxy * mm_to_px_y))))
        out[y0:y1 + 1, x0:x1 + 1] = 1
    return out > 0


def _split_eroded_lobes_voronoi(er_lbl, opened_fine, ppm=20.0):
    """Expand eroded lobes to full opened_fine perimeter while preserving a surgical seam across the thin neck."""
    H, W = er_lbl.shape
    ys, xs = np.nonzero(opened_fine)
    if len(ys) == 0:
        return np.zeros((H, W), dtype=np.uint8)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    er_c = er_lbl[y0:y1, x0:x1]
    of_c = opened_fine[y0:y1, x0:x1]
    nz_er = er_c > 0
    if not nz_er.any():
        return np.zeros((H, W), dtype=np.uint8)
    ch, cw = er_c.shape
    _, cc_vor = cv2.distanceTransformWithLabels(
        (~nz_er).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
    )
    lut = np.zeros(int(cc_vor.max()) + 1, dtype=np.int32)
    lut[cc_vor[nz_er]] = er_c[nz_er]
    vor_lbl = np.where(of_c > 0, lut[cc_vor], 0)
    seam = np.zeros((ch, cw), dtype=bool)
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        x0_a, x1_a = max(0, -dx), cw - max(0, dx)
        x0_b, x1_b = max(0, dx), cw - max(0, -dx)
        if x0_a >= x1_a or ch <= dy:
            continue
        a = vor_lbl[:ch - dy, x0_a:x1_a]
        b = vor_lbl[dy:, x0_b:x1_b]
        diff = (a > 0) & (b > 0) & (a != b)
        seam[:ch - dy, x0_a:x1_a] |= diff
        seam[dy:, x0_b:x1_b] |= diff
    k_seam = max(5, int(round(0.4 * float(ppm))) | 1)
    seam_band = cv2.dilate(seam.astype(np.uint8), np.ones((k_seam, k_seam), dtype=np.uint8)) > 0
    # Zeroing only outside er_lbl guarantees zero lobe deletion and strict 8-connectivity separation across the neck.
    vor_lbl[seam_band & (er_c == 0)] = 0
    out = np.zeros((H, W), dtype=np.uint8)
    out[y0:y1, x0:x1] = (vor_lbl > 0).astype(np.uint8)
    return out


def _rasterize_paths_tight_crop(paths, sx, sy, W, H, preparsed_pt=None):
    """Rasterize a cut group's SVG paths via exact half-open pixel-center scanline into a tight crop."""
    parsed = []
    lx0, ly0, lx1, ly1 = W, H, 0, 0
    if preparsed_pt is not None:
        raw_groups = []
        for fill_rule, pt_polys in preparsed_pt:
            scaled_list = []
            for arr in pt_polys:
                sc = np.empty_like(arr)
                sc[:, 0] = arr[:, 0] * sx
                sc[:, 1] = arr[:, 1] * sy
                scaled_list.append(sc)
            raw_groups.append((fill_rule, scaled_list))
    else:
        raw_groups = [
            (
                p.attrib.get("fill-rule", "nonzero").strip().lower(),
                _parse_svg_subpaths_float(p.attrib.get("d", ""), sx, sy, mat=p_mat),
            )
            for p, p_mat in paths
        ]

    for fill_rule, polys in raw_groups:
        valid = []
        for pts in polys:
            if len(pts) < 3:
                continue
            x0 = max(0, int(np.floor(float(pts[:, 0].min()))))
            x1 = min(W, int(np.ceil(float(pts[:, 0].max()))))
            y0 = max(0, int(np.floor(float(pts[:, 1].min()))))
            y1 = min(H, int(np.ceil(float(pts[:, 1].max()))))
            if x0 < x1 and y0 < y1:
                valid.append((pts, x0, y0, x1, y1))
                if x0 < lx0:
                    lx0 = x0
                if y0 < ly0:
                    ly0 = y0
                if x1 > lx1:
                    lx1 = x1
                if y1 > ly1:
                    ly1 = y1
        if valid:
            parsed.append((fill_rule, valid))
    if not parsed or lx0 >= lx1 or ly0 >= ly1:
        return None, 0, 0, 0, 0

    lh, lw = ly1 - ly0, lx1 - lx0
    mask = np.zeros((lh, lw), dtype=np.uint8)
    for fill_rule, valid in parsed:
        px0 = min(v[1] for v in valid)
        py0 = min(v[2] for v in valid)
        px1 = max(v[3] for v in valid)
        py1 = max(v[4] for v in valid)
        bw, bh = px1 - px0, py1 - py0

        x1_l, y1_l, x2_l, y2_l = [], [], [], []
        for pts, *_ in valid:
            x1_l.append(pts[:, 0])
            y1_l.append(pts[:, 1])
            x2_l.append(np.roll(pts[:, 0], -1))
            y2_l.append(np.roll(pts[:, 1], -1))
        ex1 = np.concatenate(x1_l)
        ey1 = np.concatenate(y1_l)
        ex2 = np.concatenate(x2_l)
        ey2 = np.concatenate(y2_l)
        dy = ey2 - ey1
        keep = dy != 0.0
        if not keep.any():
            continue
        ex1, ey1, ex2, ey2, dy = ex1[keep], ey1[keep], ex2[keep], ey2[keep], dy[keep]
        up = dy > 0.0
        ya = np.where(up, ey1, ey2)
        yb = np.where(up, ey2, ey1)
        xa = np.where(up, ex1, ex2)
        xb = np.where(up, ex2, ex1)
        inv_dy = (xb - xa) / (yb - ya)

        # Half-open scanline rule at pixel centers y_c = py0 + r + 0.5: ya <= y_c < yb
        r_start = np.maximum(0, np.ceil(ya - py0 - 0.5).astype(np.int32))
        r_end = np.minimum(bh, np.ceil(yb - py0 - 0.5).astype(np.int32))
        v_e = r_start < r_end
        if not v_e.any():
            continue
        r_start, r_end = r_start[v_e], r_end[v_e]
        ya, xa, inv_dy, up = ya[v_e], xa[v_e], inv_dy[v_e], up[v_e]

        counts = r_end - r_start
        total = int(counts.sum())
        if total == 0:
            continue
        edge_idx = np.repeat(np.arange(len(r_start), dtype=np.int32), counts)
        starts_off = np.cumsum(counts) - counts
        rows = np.repeat(r_start, counts) + (np.arange(total, dtype=np.int32) - np.repeat(starts_off, counts))
        yc = py0 + rows + 0.5
        xc = xa[edge_idx] + (yc - ya[edge_idx]) * inv_dy[edge_idx]
        cols = np.ceil(xc - px0 - 0.5).astype(np.int32)
        in_x = cols < bw
        if not in_x.any():
            continue
        rows = rows[in_x]
        cols = np.maximum(0, cols[in_x])

        # Physical drag-blade cut parity: every closed contour severs paper regardless of fill-rule="nonzero"
        diff = np.zeros((bh, bw), dtype=np.uint8)
        np.bitwise_xor.at(diff, (rows, cols), 1)
        sub = np.bitwise_xor.accumulate(diff, axis=1)
        mask[py0 - ly0:py1 - ly0, px0 - lx0:px1 - lx0] |= sub
    return mask, lx0, ly0, lx1, ly1


def _find_bg_void_merges(mask_u8, probe_u8, ppm, min_void_mm2=1.5, pad=6):
    """Detect loop/ring-pinch tears where probe_u8 (<= mask_u8) merges >=2 significant (>=min_void_mm2 or exterior) voids."""
    pad_b = np.pad(mask_u8, pad, mode="constant", constant_values=0)
    bg_b = (pad_b == 0).astype(np.uint8)
    n_vb, cc_b, st_b, _ = cv2.connectedComponentsWithStats(bg_b, connectivity=4)
    ext_lbl = int(cc_b[0, 0])
    min_void_px = max(4, int(round(float(min_void_mm2) * float(ppm) * float(ppm))))
    sig_b = [ext_lbl]
    for lb in range(1, n_vb):
        if lb != ext_lbl and int(st_b[lb, cv2.CC_STAT_AREA]) >= min_void_px:
            sig_b.append(lb)
    if len(sig_b) <= 1:
        return 0, [], None, None, ext_lbl, st_b

    pad_a = np.pad(probe_u8, pad, mode="constant", constant_values=0)
    bg_a = (pad_a == 0).astype(np.uint8)
    _n_va, cc_a = cv2.connectedComponents(bg_a, connectivity=4)

    # Since probe_u8 <= mask_u8 everywhere, every 4-connected void lb of bg_b lies inside a single
    # 4-connected component of bg_a; read one exact top-row seed pixel per significant void in O(|sig_b|).
    groups = {}
    for lb in sig_b:
        if lb == ext_lbl:
            la = int(cc_a[0, 0])
        else:
            x0_v = int(st_b[lb, cv2.CC_STAT_LEFT])
            y0_v = int(st_b[lb, cv2.CC_STAT_TOP])
            bw_v = int(st_b[lb, cv2.CC_STAT_WIDTH])
            rel_x = int(np.argmax(cc_b[y0_v, x0_v:x0_v + bw_v] == lb))
            la = int(cc_a[y0_v, x0_v + rel_x])
        groups.setdefault(la, []).append(lb)
    merges = [(la, lbs) for la, lbs in groups.items() if len(lbs) >= 2]
    tears = sum(len(lbs) - 1 for _la, lbs in merges)
    return tears, merges, cc_b, cc_a, ext_lbl, st_b


def _has_sig_interior_void(mask_u8, ppm, min_void_mm2=1.5, pad=2):
    """Fast check whether mask_u8 encloses at least one interior void >= min_void_mm2."""
    pad_b = np.pad(mask_u8, pad, mode="constant", constant_values=0)
    n_vb, cc_b, st_b, _ = cv2.connectedComponentsWithStats((pad_b == 0).astype(np.uint8), connectivity=4)
    if n_vb <= 2:
        return False
    ext_lbl = int(cc_b[0, 0])
    min_void_px = max(4, int(round(float(min_void_mm2) * float(ppm) * float(ppm))))
    for lb in range(1, n_vb):
        if lb != ext_lbl and int(st_b[lb, cv2.CC_STAT_AREA]) >= min_void_px:
            return True
    return False


def _extract_local_ring_pinch_web(mask_u8, ring_probe, ring_merges, cb_crop, ca_crop, target_neck_px, ext_lbl):
    """Isolate only sub-target_neck_px web pixels directly between merging voids, never unrelated outer rims or spars."""
    H, W = mask_u8.shape
    torn_all = (mask_u8 > 0) & (ring_probe == 0)
    web_loc = np.zeros((H, W), dtype=bool)
    if not torn_all.any() or not ring_merges:
        return web_loc
    pad_w = int(math.ceil(max(1.0, float(target_neck_px)))) + 6
    thresh = float(target_neck_px) + 2.0
    for la, lbs in ring_merges:
        if len(lbs) < 2:
            continue
        torn_la = torn_all & (ca_crop == la)
        if not torn_la.any():
            continue
        primary = ext_lbl if ext_lbl in lbs else max(lbs, key=lambda lb: int(np.count_nonzero(cb_crop == lb)))
        other_lbs = [lb for lb in lbs if lb != primary]
        other_mask = np.isin(cb_crop, other_lbs)
        ys, xs = np.nonzero(other_mask)
        if len(ys) == 0:
            continue
        y0 = max(0, int(ys.min()) - pad_w)
        y1 = min(H, int(ys.max()) + pad_w + 1)
        x0 = max(0, int(xs.min()) - pad_w)
        x1 = min(W, int(xs.max()) + pad_w + 1)
        sub_cb = cb_crop[y0:y1, x0:x1]
        sub_torn = torn_la[y0:y1, x0:x1]
        present = [lb for lb in lbs if bool((sub_cb == lb).any())]
        if len(present) < 2:
            y0, y1, x0, x1 = 0, H, 0, W
            sub_cb = cb_crop
            sub_torn = torn_la
            present = [lb for lb in lbs if bool((sub_cb == lb).any())]
        if not sub_torn.any() or len(present) < 2:
            continue
        min1 = np.full(sub_cb.shape, np.inf, dtype=np.float32)
        min2 = np.full(sub_cb.shape, np.inf, dtype=np.float32)
        for lb in present:
            vm = sub_cb == lb
            d = cv2.distanceTransform((~vm).astype(np.uint8), cv2.DIST_L2, 5)
            lt1 = d < min1
            min2 = np.where(lt1, min1, np.minimum(min2, d))
            min1 = np.where(lt1, d, min1)
        wall_sum = min1 + min2
        local_pinch = sub_torn & (wall_sum <= thresh)
        if not local_pinch.any():
            min_w = float(wall_sum[sub_torn].min())
            if math.isfinite(min_w):
                local_pinch = sub_torn & (wall_sum <= (min_w + 2.0))
        if local_pinch.any():
            web_loc[y0:y1, x0:x1] |= local_pinch
    return web_loc


def audit_svg_peel_integrity(svg_path, min_neck_mm=1.0, min_layer_max_width_mm=2.0,
                             min_layer_area_mm2=25.0, ppm=20.0, return_masks=False,
                             layer_indices=None):
    """Audit every cut layer in an SVG at 20 px/mm (default) using exact-EDT opening, 0.75x erosion, and void-merge checks."""
    with open(svg_path, "r", encoding="utf-8") as f:
        txt = f.read()
    def _empty_fail():
        out = {
            "pass_peel": False,
            "total_peel_fractures": 0,
            "total_ring_pinch_tears": 0,
            "total_vanished_parts": 0,
            "ghost_layer_count": 0,
            "open_cut_subpaths": 0,
            "min_neck_mm": float(min_neck_mm),
            "layers_detail": [],
        }
        if return_masks:
            out["composite_neck_mask"] = np.zeros((8, 8), dtype=bool)
            out["failing_layer_fragments"] = {}
        return out

    try:
        root = ET.fromstring(txt)
    except ET.ParseError:
        return _empty_fail()
    vb = parse_svg_viewbox(root)
    if vb is None:
        return _empty_fail()
    min_x, min_y, w_pt, h_pt = vb
    w_mm = w_pt * MM_PER_PT
    h_mm = h_pt * MM_PER_PT
    W, H = max(8, int(round(w_mm * ppm))), max(8, int(round(h_mm * ppm)))
    sx, sy = W / max(w_pt, 1e-6), H / max(h_pt, 1e-6)

    vb_mat = (1.0, 0.0, 0.0, 1.0, -min_x, -min_y)
    svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=vb_mat)
    cut_groups = svg_struct["cut_groups"]

    # Exact sub-pixel Euclidean distance thresholds (resolution-invariant across ppm=10, 20, 40!)
    r_open_px = 0.50 * float(min_neck_mm) * float(ppm)
    r_fine_px = 0.375 * float(min_neck_mm) * float(ppm)
    min_eroded_lobe_px = max(4, int(round(0.18 * ppm * ppm)))
    # Eroded core of a >=1.08mm-wide (~0.9-1.5mm^2) paper lobe after 1.00mm erosion is ~0.02-0.10mm^2
    # (matches 2px @ 10ppm so 20ppm certify_qa always catches any rim pinch that splits at 10ppm!)
    min_pinch_seed_px = max(2, int(round(0.015 * ppm * ppm)))

    details = []
    total_fractures = 0
    total_ring_tears = 0
    total_vanished = 0
    ghost_count = int(svg_struct.get("hidden_cut_count", 0)) + int(svg_struct.get("hidden_pen_count", 0))
    total_open_subpaths = 0
    composite_neck_mask = np.zeros((H, W), dtype=bool) if return_masks else None
    failing_layer_fragments = {} if return_masks else None
    failing_ring_pinch_layers = [] if return_masks else None
    only_indices = {int(i) for i in layer_indices} if layer_indices is not None else None

    for l_idx, (gid, paths) in enumerate(cut_groups):
        if only_indices is not None and l_idx not in only_indices:
            details.append({
                "layer_id": gid,
                "area_mm2": 0.0,
                "max_width_mm": 0.0,
                "n_before": 1,
                "n_after_open": 1,
                "peel_fractures": 0,
                "ring_pinch_tears": 0,
                "vanished_parts": 0,
                "open_cut_subpaths": 0,
                "is_ghost": False,
                "skipped": True,
            })
            continue
        if not paths:
            ghost_count += 1
            details.append({
                "layer_id": gid,
                "area_mm2": 0.0,
                "max_width_mm": 0.0,
                "n_before": 0,
                "n_after_open": 0,
                "peel_fractures": 0,
                "ring_pinch_tears": 0,
                "vanished_parts": 0,
                "open_cut_subpaths": 0,
                "is_ghost": True,
            })
            continue

        layer_open, _total_closed_rings, preparsed_pt = _preparse_paths_rings_pt(paths)
        total_open_subpaths += layer_open
        mask, lx0, ly0, lx1, ly1 = _rasterize_paths_tight_crop(paths, sx, sy, W, H, preparsed_pt=preparsed_pt)
        nz_px = int(cv2.countNonZero(mask)) if mask is not None else 0
        if mask is None or nz_px == 0:
            ghost_count += 1
            details.append({
                "layer_id": gid,
                "area_mm2": 0.0,
                "max_width_mm": 0.0,
                "n_before": 0,
                "n_after_open": 0,
                "peel_fractures": 0,
                "ring_pinch_tears": 0,
                "vanished_parts": 0,
                "open_cut_subpaths": int(layer_open),
                "is_ghost": True,
            })
            continue

        lh, lw = mask.shape
        area_mm2 = float(nz_px) / (ppm * ppm)
        # Pad 1-px zero border on tight crop so canvas/bbox edges act as true outer sheet edges (bit-identical to full canvas!)
        pad_m1 = np.pad(mask, 1, mode="constant", constant_values=0)
        dist = cv2.distanceTransform(pad_m1, cv2.DIST_L2, 5)[1:-1, 1:-1]
        max_w_mm = 2.0 * float(dist.max()) / ppm
        n_b, cc_b = cv2.connectedComponents(mask, connectivity=8)
        st_b = None
        if n_b > 2:
            n_b, cc_b, st_b, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        ext_polys = _extract_vector_exteriors_mm(paths, preparsed_pt=preparsed_pt)
        n_vec_ext = len(ext_polys)
        vec_tiny_crumbs = sum(1 for sp in ext_polys if float(sp.area) < 1.0)
        n_before = max(n_b - 1, n_vec_ext)
        # Exact inscribed-diameter EDT opening (1.0 * min_neck_mm) & fine erosion (0.75 * min_neck_mm):
        # in cv2.distanceTransform, a k-px bar has max(dist) = (k+1)/2 -> inscribed diameter is (2*dist - 1)/ppm,
        # so exact radius threshold is r_px + 0.5 while center-to-center reconstruction radius is r_px.
        er_open = (dist >= (r_open_px + 0.5)).astype(np.uint8)
        er_pinch = (dist >= r_open_px).astype(np.uint8)
        eroded_fine = (dist >= (r_fine_px + 0.5)).astype(np.uint8)
        opened = None
        opened_fine = None

        def _find_eroded_pinch_lobes(er_open_sub, er_pinch_sub, er_fine_sub):
            # Hysteresis min_neck_mm erosion: catches short (<min_neck_mm) hourglass necks where opening's
            # dilation re-bridges across the pinch, while avoiding even-pixel bar bias on >=min_neck_mm necks.
            n_ep, cc_ep = cv2.connectedComponents(er_pinch_sub, connectivity=8)
            if n_ep > 2:
                eo_vals = cc_ep[er_open_sub > 0]
                if eo_vals.size > 0:
                    counts = np.bincount(eo_vals, minlength=n_ep)
                    sig_ep = [el for el in range(1, n_ep) if int(counts[el]) >= min_pinch_seed_px]
                    if len(sig_ep) > 1:
                        return cc_ep, sig_ep
            n_er, cc_er, st_er, _ = cv2.connectedComponentsWithStats(er_fine_sub, connectivity=8)
            sig_er = [
                el for el in range(1, n_er)
                if int(st_er[el, cv2.CC_STAT_AREA]) >= min_eroded_lobe_px
            ]
            if len(sig_er) > 1:
                return cc_er, sig_er
            return None, []

        def _get_opened():
            nonlocal opened
            if opened is None:
                if cv2.countNonZero(er_open) > 0:
                    d_open = cv2.distanceTransform((er_open == 0).astype(np.uint8), cv2.DIST_L2, 5)
                    opened = ((d_open <= r_open_px) & (mask > 0)).astype(np.uint8)
                else:
                    opened = np.zeros_like(mask)
            return opened

        def _get_opened_fine():
            nonlocal opened_fine
            if opened_fine is None:
                if cv2.countNonZero(eroded_fine) > 0:
                    d_fine = cv2.distanceTransform((eroded_fine == 0).astype(np.uint8), cv2.DIST_L2, 5)
                    opened_fine = ((d_fine <= r_fine_px) & (mask > 0)).astype(np.uint8)
                else:
                    opened_fine = np.zeros_like(mask)
            return opened_fine

        # Multi-scale per-component accounting: checks 1.0mm opening, 0.75mm direct erosion, AND vector confetti crumbs!
        fractures = 0
        vanished = int(vec_tiny_crumbs)
        er_lbl_map = None
        next_er_id = 1

        if n_b == 2:
            # Fast exact path for single-component layers: if er_open has 1 CC, chamfer symmetry guarantees n_after == 1
            n_er_open = (cv2.connectedComponents(er_open, connectivity=8)[0] - 1) if cv2.countNonZero(er_open) > 0 else 0
            if n_er_open == 0:
                n_after = 0
                vanished += 1
            elif n_er_open == 1:
                n_after = 1
                n_er_fast = cv2.connectedComponents(eroded_fine, connectivity=8)[0] if cv2.countNonZero(eroded_fine) > 0 else 1
                if n_er_fast > 2:
                    n_er, cc_er, st_er, _ = cv2.connectedComponentsWithStats(eroded_fine, connectivity=8)
                    sig_er_lbls = [
                        el for el in range(1, n_er)
                        if int(st_er[el, cv2.CC_STAT_AREA]) >= min_eroded_lobe_px
                    ]
                else:
                    cc_er, sig_er_lbls = None, []
                if len(sig_er_lbls) > 1:
                    fractures += len(sig_er_lbls) - 1
                    if return_masks:
                        er_lbl_map = np.zeros((lh, lw), dtype=np.int32)
                        for el in sig_er_lbls:
                            er_lbl_map[cc_er == el] = next_er_id
                            next_er_id += 1
            else:
                op_m = _get_opened()
                n_after = cv2.connectedComponents(op_m, connectivity=8)[0] - 1
                if n_after == 0:
                    vanished += 1
                elif n_after > 1:
                    fractures += n_after - 1
                else:
                    cc_er, sig_er_lbls = _find_eroded_pinch_lobes(er_open, er_pinch, eroded_fine)
                    if len(sig_er_lbls) > 1:
                        fractures += len(sig_er_lbls) - 1
                        if return_masks:
                            er_lbl_map = np.zeros((lh, lw), dtype=np.int32)
                            for el in sig_er_lbls:
                                er_lbl_map[cc_er == el] = next_er_id
                                next_er_id += 1
        else:
            op_m = _get_opened()
            n_after = cv2.connectedComponents(op_m, connectivity=8)[0] - 1
            for lbl in range(1, n_b):
                cx0 = int(st_b[lbl, cv2.CC_STAT_LEFT])
                cy0 = int(st_b[lbl, cv2.CC_STAT_TOP])
                cw = int(st_b[lbl, cv2.CC_STAT_WIDTH])
                ch = int(st_b[lbl, cv2.CC_STAT_HEIGHT])
                comp_m = cc_b[cy0:cy0 + ch, cx0:cx0 + cw] == lbl
                sub_open = (comp_m & (op_m[cy0:cy0 + ch, cx0:cx0 + cw] > 0)).astype(np.uint8)
                n_sub = cv2.connectedComponents(sub_open, connectivity=8)[0] - 1
                if n_sub == 0:
                    vanished += 1
                elif n_sub > 1:
                    fractures += n_sub - 1
                else:
                    sub_eo = (comp_m & (er_open[cy0:cy0 + ch, cx0:cx0 + cw] > 0)).astype(np.uint8)
                    sub_ep = (comp_m & (er_pinch[cy0:cy0 + ch, cx0:cx0 + cw] > 0)).astype(np.uint8)
                    sub_ef = (comp_m & (eroded_fine[cy0:cy0 + ch, cx0:cx0 + cw] > 0)).astype(np.uint8)
                    cc_er, sig_er_lbls = _find_eroded_pinch_lobes(sub_eo, sub_ep, sub_ef)
                    if len(sig_er_lbls) > 1:
                        fractures += len(sig_er_lbls) - 1
                        if return_masks:
                            if er_lbl_map is None:
                                er_lbl_map = np.zeros((lh, lw), dtype=np.int32)
                            sub_map = er_lbl_map[cy0:cy0 + ch, cx0:cx0 + cw]
                            for el in sig_er_lbls:
                                sub_map[cc_er == el] = next_er_id
                                next_er_id += 1

        # Loop/ring-pinch tear check (R3#1): catch sub-min_neck_mm webs separating >=1.5mm^2 voids (or void & exterior)
        # even when the remaining C-shaped cardstock loop stays n_after == 1!
        ring_tears = 0
        ring_probe = None
        ring_merges = []
        ring_cb = None
        ring_ca = None
        ring_ext = -1
        ring_pad = 6
        if n_after >= 1:
            # Reuse 1-px padded pad_m1 for exact O(1)-allocation background 4-CC screening!
            n_vb_1, cc_b_1, st_b_1, _ = cv2.connectedComponentsWithStats((pad_m1 == 0).astype(np.uint8), connectivity=4)
            sig_seeds_1 = []
            if n_vb_1 > 2:
                ext_lbl_1 = int(cc_b_1[0, 0])
                min_void_px_r = max(4, int(round(1.5 * float(ppm) * float(ppm))))
                sig_seeds_1.append((ext_lbl_1, 0, 0))
                for lb_1 in range(1, n_vb_1):
                    if lb_1 != ext_lbl_1 and int(st_b_1[lb_1, cv2.CC_STAT_AREA]) >= min_void_px_r:
                        x0_v1 = int(st_b_1[lb_1, cv2.CC_STAT_LEFT])
                        y0_v1 = int(st_b_1[lb_1, cv2.CC_STAT_TOP])
                        bw_v1 = int(st_b_1[lb_1, cv2.CC_STAT_WIDTH])
                        rx_v1 = int(np.argmax(cc_b_1[y0_v1, x0_v1:x0_v1 + bw_v1] == lb_1))
                        sig_seeds_1.append((lb_1, y0_v1, x0_v1 + rx_v1))
            if len(sig_seeds_1) > 1:
                pad_eo_1 = np.pad(er_open, 1, mode="constant", constant_values=0)
                _nv_eo, cc_eo_1 = cv2.connectedComponents((pad_eo_1 == 0).astype(np.uint8), connectivity=4)
                seen_eo = set()
                tears_eo = 0
                for _lb_s, sy_s, sx_s in sig_seeds_1:
                    la_eo = int(cc_eo_1[sy_s, sx_s])
                    if la_eo in seen_eo:
                        tears_eo += 1
                    else:
                        seen_eo.add(la_eo)
                if tears_eo > 0:
                    op_m_bg = _get_opened()
                    tears_op, m_op, cb_op, ca_op, ext_op, _sb_op = _find_bg_void_merges(
                        mask, op_m_bg, ppm, min_void_mm2=1.5, pad=ring_pad
                    )
                    if tears_op > 0:
                        ring_tears = int(tears_op)
                        ring_probe, ring_merges, ring_cb, ring_ca, ring_ext = op_m_bg, m_op, cb_op, ca_op, ext_op
                    elif cv2.countNonZero(er_pinch) > 0:
                        tears_pinch, m_ep, cb_ep, ca_ep, ext_ep, _sb_ep = _find_bg_void_merges(
                            mask, er_pinch, ppm, min_void_mm2=1.5, pad=ring_pad
                        )
                        if tears_pinch > 0:
                            ring_tears = int(tears_pinch)
                            ring_probe, ring_merges, ring_cb, ring_ca, ring_ext = er_pinch, m_ep, cb_ep, ca_ep, ext_ep
                    if ring_tears > 0:
                        fractures += ring_tears

        is_ghost = (max_w_mm < min_layer_max_width_mm) or (area_mm2 < min_layer_area_mm2)

        total_fractures += fractures
        total_ring_tears += ring_tears
        total_vanished += vanished
        if is_ghost:
            ghost_count += 1

        if return_masks and (fractures > 0 or vanished > 0 or is_ghost):
            op_m = _get_opened()
            of_m = _get_opened_fine()
            composite_neck_mask[ly0:ly1, lx0:lx1] |= (mask > 0) & ((op_m == 0) | (of_m == 0))
        # Emit bridge fragments for fractured OR Potrace-pinched layers (concepts/peel_integrity skips multi-piece loose letters via n_orig_cc > 1)
        if return_masks and (fractures > 0 or vanished > 0 or n_before > 1):
            m_lidx = re.match(r"^L(\d{2})_", gid)
            if m_lidx:
                n_raster_cc = n_b - 1
                if n_raster_cc > 1:
                    src_cc = mask
                elif er_lbl_map is not None:
                    src_cc = _split_eroded_lobes_voronoi(er_lbl_map, _get_opened_fine(), ppm=ppm)
                else:
                    src_cc = _get_opened()
                n_o, cc_o, st_o, _ = cv2.connectedComponentsWithStats(src_cc, connectivity=8)
                if n_o <= 2 and n_raster_cc == 1 and n_vec_ext > 1:
                    n_of, cc_of, st_of, _ = cv2.connectedComponentsWithStats(_get_opened_fine(), connectivity=8)
                    if n_of > 2:
                        n_o, cc_o, st_o = n_of, cc_of, st_of
                if n_o > 2:
                    areas_o = [st_o[lbl, cv2.CC_STAT_AREA] for lbl in range(1, n_o)]
                    main_lbl = 1 + int(np.argmax(areas_o))
                    main_m = np.zeros((H, W), dtype=bool)
                    main_m[ly0:ly1, lx0:lx1] = (cc_o == main_lbl)
                    frags = []
                    for lbl in range(1, n_o):
                        if lbl == main_lbl:
                            continue
                        fg_full = np.zeros((H, W), dtype=bool)
                        fg_full[ly0:ly1, lx0:lx1] = (cc_o == lbl)
                        frags.append(fg_full)
                    failing_layer_fragments[int(m_lidx.group(1))] = (main_m, frags)
                elif n_raster_cc == 1 and n_vec_ext > 1:
                    mm_to_px_x = W / max(w_mm, 1e-6)
                    mm_to_px_y = H / max(h_mm, 1e-6)
                    main_idx = int(np.argmax([float(sp.area) for sp in ext_polys]))
                    main_v = _rasterize_geom_mm(ext_polys[main_idx], H, W, mm_to_px_x, mm_to_px_y)
                    frags_v = []
                    for j_ext, sp in enumerate(ext_polys):
                        if j_ext == main_idx:
                            continue
                        fg_v = _rasterize_geom_mm(sp, H, W, mm_to_px_x, mm_to_px_y)
                        if not fg_v.any():
                            continue
                        if (fg_v & (~main_v)).any():
                            fg_v = fg_v & (~main_v)
                        elif (main_v & (~fg_v)).any():
                            main_v = main_v & (~fg_v)
                        frags_v.append(fg_v)
                    if main_v.any() and frags_v:
                        failing_layer_fragments[int(m_lidx.group(1))] = (main_v, frags_v)
                elif ring_tears > 0 and ring_probe is not None and ring_merges:
                    # Emit ONLY the localized torn ring-pinch web between merging voids (never outer perimeter rims or masts!)
                    cb_crop = ring_cb[ring_pad:-ring_pad, ring_pad:-ring_pad]
                    ca_crop = ring_ca[ring_pad:-ring_pad, ring_pad:-ring_pad]
                    web_loc = _extract_local_ring_pinch_web(
                        mask, ring_probe, ring_merges, cb_crop, ca_crop, float(min_neck_mm) * float(ppm), ring_ext
                    )
                    if web_loc.any():
                        main_r_full = np.zeros((H, W), dtype=bool)
                        main_r_full[ly0:ly1, lx0:lx1] = (mask > 0) & (~web_loc)
                        web_full = np.zeros((H, W), dtype=bool)
                        web_full[ly0:ly1, lx0:lx1] = web_loc
                        if not main_r_full.any():
                            main_r_full[ly0:ly1, lx0:lx1] = mask > 0
                        failing_layer_fragments[int(m_lidx.group(1))] = (main_r_full, [web_full])
                        failing_ring_pinch_layers.append(int(m_lidx.group(1)))

        details.append({
            "layer_id": gid,
            "area_mm2": round(area_mm2, 1),
            "max_width_mm": round(max_w_mm, 2),
            "n_before": int(n_before),
            "n_after_open": int(n_after),
            "peel_fractures": int(fractures),
            "ring_pinch_tears": int(ring_tears),
            "vanished_parts": int(vanished),
            "open_cut_subpaths": int(layer_open),
            "is_ghost": bool(is_ghost),
        })

    out = {
        "pass_peel": (
            len(details) > 0
            and total_fractures == 0
            and total_vanished == 0
            and ghost_count == 0
            and total_open_subpaths == 0
        ),
        "total_peel_fractures": int(total_fractures),
        "total_ring_pinch_tears": int(total_ring_tears),
        "total_vanished_parts": int(total_vanished),
        "ghost_layer_count": int(ghost_count),
        "open_cut_subpaths": int(total_open_subpaths),
        "min_neck_mm": float(min_neck_mm),
        "layers_detail": details,
    }
    if return_masks:
        out["composite_neck_mask"] = composite_neck_mask
        out["failing_layer_fragments"] = failing_layer_fragments
        out["failing_ring_pinch_layers"] = failing_ring_pinch_layers
    return out


_SYMMETRIC_MOTIF_TOKENS = (
    "bauble", "ornament", "snowflake", "mandala", "rosette",
    "wheel", "starburst", "medallion", "gear", "compass", "crest", "floret",
)
_ASYMMETRIC_ORGANIC_HERO_RE = re.compile(
    r"\b(?:wolf|wolves|fox|foxes|deer|stag|elk|dog|cat|bear|bird|cardinal|owl|eagle|hawk|koi|fish|turtle|"
    r"lion|tiger|dragon|horse|unicorn|mermaid|fairy|person|people|human|man|woman|child|santa|elf|gnome|"
    r"nutcracker|camper|van|train|locomotive|boat|sailboat|lighthouse|cabin|cottage|castle|tree|pine|"
    r"spruce|fir|cactus|mountain|hill|cliff|canyon|mesa|cloud|wave|river|ocean|waterfall)\b",
    re.IGNORECASE,
)


def _compute_local_sym_centers(sub_b: np.ndarray) -> List[Tuple[float, float]]:
    """Return deduplicated local symmetry axis candidates (DT hub peak, bbox center, mass centroid)."""
    h_s, w_s = sub_b.shape[:2]
    ys, xs = np.nonzero(sub_b)
    if len(ys) == 0:
        return []
    cands: List[Tuple[float, float]] = []
    # 1. Distance-transform peak of filled silhouette (stays anchored to central hub even when 1 outer petal is missing)
    filled = binary_fill_holes(sub_b).astype(np.uint8)
    dt = cv2.distanceTransform(np.pad(filled, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
    d_max = float(dt.max()) if dt.size else 0.0
    if d_max > 0.0:
        py, px = np.nonzero(dt >= 0.90 * d_max)
        if len(px) > 0:
            cands.append((float(px.mean()), float(py.mean())))
    # 2. Tight bounding-box center
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cands.append((0.5 * float(x0 + x1), 0.5 * float(y0 + y1)))
    # 3. Mass centroid
    cands.append((float(xs.mean()), float(ys.mean())))

    dedup: List[Tuple[float, float]] = []
    for cx, cy in cands:
        if not any(math.hypot(cx - ox, cy - oy) <= 1.25 for ox, oy in dedup):
            dedup.append((cx, cy))
    return dedup


def _rot_dn_consensus(
    bin_mask: np.ndarray,
    cx: float,
    cy: float,
    n_fold: int,
    *,
    min_prec: float = 0.0,
    min_missing_px: int = 0,
    max_missing_frac: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Rotate bin_mask across D_n folds around (cx, cy) and measure majority consensus + completed rot_iou."""
    sh, sw = bin_mask.shape[:2]
    src_f = bin_mask.astype(np.float32)
    votes = bin_mask.astype(np.int32, copy=True)
    raw_ious: List[float] = []
    for k in range(1, n_fold):
        ang = 360.0 * float(k) / float(n_fold)
        mat = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot_k = cv2.warpAffine(src_f, mat, (sw, sh), flags=cv2.INTER_LINEAR) >= 0.48
        votes += rot_k.astype(np.int32)
        inter_r = int((bin_mask & rot_k).sum())
        uni_r = int((bin_mask | rot_k).sum())
        raw_ious.append(float(inter_r) / float(max(1, uni_r)))

    mean_raw_iou = sum(raw_ious) / float(max(1, len(raw_ious)))
    req_votes = max(2, int(math.ceil(0.75 * float(n_fold))))
    consensus = votes >= req_votes
    missing = consensus & (~bin_mask)
    src_px = max(1, int(bin_mask.sum()))
    prec = float((bin_mask & consensus).sum()) / float(src_px)

    miss_px = int(missing.sum())
    if prec < min_prec or miss_px < min_missing_px or float(miss_px) > max_missing_frac * float(src_px):
        return consensus, missing, prec, 0.0, mean_raw_iou

    # Measure full rotational IoU of the majority-voted candidate shape to reject organic asymmetric blobs
    cand = bin_mask | missing
    cand_f = cand.astype(np.float32)
    ious: List[float] = []
    for k in range(1, n_fold):
        ang = 360.0 * float(k) / float(n_fold)
        mat = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot_c = cv2.warpAffine(cand_f, mat, (sw, sh), flags=cv2.INTER_LINEAR) >= 0.48
        inter = int((cand & rot_c).sum())
        uni = int((cand | rot_c).sum())
        ious.append(float(inter) / float(max(1, uni)))
    min_rot_iou = min(ious) if ious else 0.0
    return consensus, missing, prec, min_rot_iou, mean_raw_iou


def heal_local_motif_symmetry(
    mask_bool: np.ndarray,
    ppm: float,
    *,
    support_env: Optional[np.ndarray] = None,
    allow_glitter: bool = False,
    motif_hint: str = "",
    pre_peel_mask: Optional[np.ndarray] = None,
    protect_holes: bool = True,
    multi_cc_cluster: bool = False,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Selectively protect and majority-vote heal symmetrical geometric ornaments around each local centroid.

    Never fires on organic/asymmetric shapes whose pre-peel / consensus symmetry is below 0.78.
    Restored sectors meet cuttable gauge (>= 1.25 mm matte, >= 1.35 mm glitter).
    """
    m = np.asarray(mask_bool, dtype=bool)
    H, W = m.shape[:2]
    p = max(float(ppm), 1e-6)
    p2 = p * p
    if not m.any():
        return m.copy(), {"healed_components": 0, "added_px": 0, "healed_holes": 0}

    sup = (
        np.asarray(support_env, dtype=bool)
        if (support_env is not None and support_env.shape == (H, W))
        else np.ones((H, W), dtype=bool)
    )
    norm_hint = re.sub(r"[_-]+", " ", str(motif_hint or "")).lower()
    has_tag = any(tok in norm_hint for tok in _SYMMETRIC_MOTIF_TOKENS)
    if (not has_tag) and _ASYMMETRIC_ORGANIC_HERO_RE.search(norm_hint):
        return m.copy(), {"healed_components": 0, "added_px": 0, "healed_holes": 0}
    min_comp_area_mm2 = 4.5 if has_tag else 12.0
    min_heal_w_mm = float(GLITTER_MIN_PEEL_NECK_MM) if allow_glitter else 1.25
    min_restore_mm2 = 6.0

    out = m.copy()
    healed_components = 0
    healed_holes = 0
    added_px_total = 0
    k3 = np.ones((3, 3), dtype=np.uint8)
    r_gauge = max(1, int(round(0.50 * min_heal_w_mm * p)))
    k_gauge = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_gauge + 1, 2 * r_gauge + 1))
    r_sec_open = max(1, int(round(0.475 * p)))
    k_sec_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sec_open + 1, 2 * r_sec_open + 1))

    def _filter_real_missing_sectors(miss_b: np.ndarray) -> np.ndarray:
        """Retain only genuine missing structural sectors (>= 6.0 mm^2), ignoring <=1px boundary jitter and 2x2 burrs."""
        if not miss_b.any():
            return miss_b
        op_m = (cv2.morphologyEx(miss_b.astype(np.uint8), cv2.MORPH_OPEN, k_sec_open) > 0) & miss_b
        if not op_m.any():
            return np.zeros_like(miss_b, dtype=bool)
        n_ms, l_ms, st_ms, _ = cv2.connectedComponentsWithStats(op_m.astype(np.uint8), connectivity=8)
        kept_ms = np.zeros_like(miss_b, dtype=bool)
        for mid in range(1, n_ms):
            if float(st_ms[mid, cv2.CC_STAT_AREA]) / p2 >= 6.0:
                kept_ms |= (cv2.dilate((l_ms == mid).astype(np.uint8), k3) > 0) & miss_b
        return kept_ms

    def _heal_roi_mask(
        roi_m: np.ndarray,
        roi_sup: np.ndarray,
        roi_pre: Optional[np.ndarray],
        *,
        enforce_single_cc: bool,
    ) -> Tuple[np.ndarray, bool, int]:
        rh, rw = roi_m.shape[:2]
        centers = _compute_local_sym_centers(roi_m)
        if roi_pre is not None and roi_pre.any():
            for pcx, pcy in _compute_local_sym_centers(roi_pre):
                if not any(math.hypot(pcx - ox, pcy - oy) <= 1.25 for ox, oy in centers):
                    centers.insert(0, (pcx, pcy))
        if not centers:
            return roi_m, False, 0

        # Embed inside a rotation-safe square canvas centered on (cx, cy) so 45/60/90 deg rotations never clip
        side = max(rh, rw)
        S = int(math.ceil(side * 1.45)) + 16
        if S % 2 == 0:
            S += 1
        hc = float(S // 2)

        best_score = -1.0
        best_extra: Optional[np.ndarray] = None
        best_dx_dy = (0, 0)
        best_pre_ok = False

        for cx, cy in centers[:3]:
            dx = int(round(hc - cx))
            dy = int(round(hc - cy))
            sq_m = np.zeros((S, S), dtype=bool)
            y_src0 = max(0, -dy)
            y_src1 = min(rh, S - dy)
            x_src0 = max(0, -dx)
            x_src1 = min(rw, S - dx)
            if y_src1 <= y_src0 or x_src1 <= x_src0:
                continue
            sq_m[y_src0 + dy : y_src1 + dy, x_src0 + dx : x_src1 + dx] = roi_m[y_src0:y_src1, x_src0:x_src1]

            sq_pre = None
            if roi_pre is not None and roi_pre.any():
                sq_pre = np.zeros((S, S), dtype=bool)
                sq_pre[y_src0 + dy : y_src1 + dy, x_src0 + dx : x_src1 + dx] = roi_pre[y_src0:y_src1, x_src0:x_src1]

            coarse_m = None
            coarse_hc = hc
            if S > 241:
                c_side = 161
                coarse_m = cv2.resize(sq_m.astype(np.uint8), (c_side, c_side), interpolation=cv2.INTER_AREA) > 0
                coarse_hc = float(c_side // 2)

            min_miss_px_raw = max(1, int(math.floor(min_restore_mm2 * p2)))
            for n_fold in (8, 6, 12, 5, 4):
                if coarse_m is not None:
                    _, _, c_prec, _, c_raw_iou = _rot_dn_consensus(
                        coarse_m, coarse_hc, coarse_hc, n_fold, min_prec=1.01
                    )
                    if c_prec < 0.68 or c_raw_iou < 0.52:
                        continue
                _cons, miss_raw, prec, min_riou, raw_riou = _rot_dn_consensus(
                    sq_m,
                    hc,
                    hc,
                    n_fold,
                    min_prec=0.76,
                    min_missing_px=min_miss_px_raw,
                    max_missing_frac=0.50,
                )
                miss = _filter_real_missing_sectors(miss_raw)
                miss_mm2 = float(miss.sum()) / p2
                if miss_mm2 < min_restore_mm2 or float(miss.sum()) > 0.45 * float(max(1, sq_m.sum())):
                    continue
                pre_sym_ok = False
                if sq_pre is not None:
                    _, _, _, pre_riou, pre_raw = _rot_dn_consensus(sq_pre, hc, hc, n_fold)
                    pre_sym_ok = max(pre_riou, pre_raw) >= 0.78
                    if (not has_tag) and not pre_sym_ok:
                        continue
                req_prec = 0.76 if (has_tag or pre_sym_ok) else 0.82
                req_riou = 0.78 if (has_tag or pre_sym_ok) else 0.84
                if prec >= req_prec and min_riou >= req_riou:
                    sc = float(min_riou + 0.5 * prec + (0.05 if pre_sym_ok else 0.0))
                    if sc > best_score:
                        best_score = sc
                        best_extra = miss
                        best_dx_dy = (dx, dy)
                        best_pre_ok = True

            # Bilateral D_2 fallback ONLY when motif is tagged geometric OR pre-peel mask was itself bilaterally symmetric (>= 0.82) and lost pixels
            if best_extra is None:
                allow_bi = bool(has_tag)
                if (not allow_bi) and sq_pre is not None:
                    pre_lost_mm2 = float((sq_pre & (~sq_m)).sum()) / p2
                    if pre_lost_mm2 >= 6.0:
                        for fl_pre in (np.fliplr(sq_pre), np.flipud(sq_pre)):
                            u_p = int((sq_pre | fl_pre).sum())
                            if u_p > 0 and float((sq_pre & fl_pre).sum()) / float(u_p) >= 0.82:
                                allow_bi = True
                                break
                if allow_bi:
                    flip_h = np.fliplr(sq_m)
                    flip_v = np.flipud(sq_m)
                    for fl in (flip_h, flip_v):
                        inter_f = int((sq_m & fl).sum())
                        uni_f = int((sq_m | fl).sum())
                        b_iou = float(inter_f) / float(max(1, uni_f))
                        thr_bi = 0.78 if has_tag else 0.84
                        if b_iou >= thr_bi:
                            miss_bi = _filter_real_missing_sectors(fl & (~sq_m))
                            if float(miss_bi.sum()) / p2 >= min_restore_mm2 and float(miss_bi.sum()) <= 0.30 * float(max(1, sq_m.sum())):
                                best_score = b_iou
                                best_extra = miss_bi
                                best_dx_dy = (dx, dy)
                                best_pre_ok = True
                                break

        holes_healed_cnt = 0
        res_m = roi_m.copy()
        changed_here = False
        if best_extra is not None and best_pre_ok:
            dx, dy = best_dx_dy
            y_src0 = max(0, -dy)
            y_src1 = min(rh, S - dy)
            x_src0 = max(0, -dx)
            x_src1 = min(rw, S - dx)
            restored_roi = np.zeros((rh, rw), dtype=bool)
            restored_roi[y_src0:y_src1, x_src0:x_src1] = best_extra[y_src0 + dy : y_src1 + dy, x_src0 + dx : x_src1 + dx]
            # Enforce cuttable gauge (>= min_heal_w_mm) on newly synthesized sector pixels cleanly inside roi_sup
            rest_u8 = restored_roi.astype(np.uint8)
            dt_r = cv2.distanceTransform(np.pad(rest_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            r_need = 0.50 * min_heal_w_mm * p
            if float(dt_r[rest_u8 > 0].max() if rest_u8.any() else 0.0) < r_need:
                dil_r = (cv2.dilate(rest_u8, k3) > 0) & roi_sup
                restored_roi = restored_roi | (dil_r & (~roi_m))
                dt_r2 = cv2.distanceTransform(
                    np.pad((roi_m | restored_roi).astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                thin_new = restored_roi & (dt_r2 < r_need)
                if thin_new.any():
                    restored_roi |= (cv2.dilate(thin_new.astype(np.uint8), k3) > 0) & roi_sup
            restored_roi &= roi_sup
            if restored_roi.any():
                cand_roi = roi_m | restored_roi
                if enforce_single_cc:
                    # Bridge any <= 1.5 px gap between restored sector and host so max_pieces == 1
                    n_c_after = int(cv2.connectedComponents(cand_roi.astype(np.uint8), connectivity=8)[0] - 1)
                    if n_c_after > 1:
                        bridged = cv2.morphologyEx(cand_roi.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
                        cand_roi = (cand_roi | (bridged & roi_sup))
                    cand_roi = _keep_largest_cc(cand_roi)
                if np.any(cand_roi ^ roi_m):
                    res_m = cand_roi
                    changed_here = True

        # Also heal asymmetrical filled-over petal cutouts inside an intact symmetric ornament
        if protect_holes:
            holes_m = binary_fill_holes(res_m) & (~res_m)
            if holes_m.any():
                nh, _, sth, _ = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=4)
                sig_h = sum(1 for hi in range(1, nh) if float(sth[hi, cv2.CC_STAT_AREA]) / p2 >= 1.2)
                if sig_h >= 3:
                    for cx, cy in centers[:2]:
                        dx = int(round(hc - cx))
                        dy = int(round(hc - cy))
                        sq_h = np.zeros((S, S), dtype=bool)
                        y_src0, y_src1 = max(0, -dy), min(rh, S - dy)
                        x_src0, x_src1 = max(0, -dx), min(rw, S - dx)
                        if y_src1 <= y_src0 or x_src1 <= x_src0:
                            continue
                        sq_h[y_src0 + dy : y_src1 + dy, x_src0 + dx : x_src1 + dx] = holes_m[y_src0:y_src1, x_src0:x_src1]
                        for n_fold in (8, 6, 12, 5, 4):
                            _ch, miss_h, prec_h, min_riou_h, _ = _rot_dn_consensus(sq_h, hc, hc, n_fold)
                            if float(miss_h.sum()) / p2 < min_restore_mm2 or float(miss_h.sum()) > 0.45 * float(max(1, sq_h.sum())):
                                continue
                            if prec_h >= 0.78 and min_riou_h >= 0.78:
                                hole_roi = np.zeros((rh, rw), dtype=bool)
                                hole_roi[y_src0:y_src1, x_src0:x_src1] = miss_h[y_src0 + dy : y_src1 + dy, x_src0 + dx : x_src1 + dx]
                                inner_wall = cv2.erode(binary_fill_holes(res_m).astype(np.uint8), k_gauge) > 0
                                hole_roi &= res_m & inner_wall
                                if float(hole_roi.sum()) / p2 >= min_restore_mm2:
                                    res_m = res_m & (~hole_roi)
                                    holes_healed_cnt += 1
                                    changed_here = True
                                    break
        return res_m, changed_here, holes_healed_cnt

    if multi_cc_cluster and has_tag:
        # Handle detached rosette/petal ring on a FLAT_GLUE layer as one local ROI
        ys, xs = np.nonzero(m)
        pad_c = max(6, int(round(3.0 * p)))
        ry0, rx0 = max(0, int(ys.min()) - pad_c), max(0, int(xs.min()) - pad_c)
        ry1, rx1 = min(H, int(ys.max()) + 1 + pad_c), min(W, int(xs.max()) + 1 + pad_c)
        pre_roi = pre_peel_mask[ry0:ry1, rx0:rx1] if (pre_peel_mask is not None and pre_peel_mask.shape == (H, W)) else None
        healed_roi, chg, h_cnt = _heal_roi_mask(m[ry0:ry1, rx0:rx1], sup[ry0:ry1, rx0:rx1], pre_roi, enforce_single_cc=False)
        if chg:
            out[ry0:ry1, rx0:rx1] = healed_roi
            healed_components += 1
            healed_holes += h_cnt
            added_px_total += int((healed_roi & (~m[ry0:ry1, rx0:rx1])).sum())
        return out, {"healed_components": healed_components, "added_px": added_px_total, "healed_holes": healed_holes}

    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    for cid in range(1, n_cc):
        area_px_c = int(stats[cid, cv2.CC_STAT_AREA])
        area_mm2 = float(area_px_c) / p2
        if area_mm2 < min_comp_area_mm2:
            continue
        comp_full = lbls == cid
        # Never symmetrize full-bleed scenery/frame-anchored sheets (>=3 borders >=80% covered or >35% of canvas unless explicitly tagged)
        if not has_tag:
            bcov_c = (
                float(comp_full[0, :].mean()),
                float(comp_full[-1, :].mean()),
                float(comp_full[:, 0].mean()),
                float(comp_full[:, -1].mean()),
            )
            if sum(1 for c in bcov_c if c >= 0.80) >= 3 or float(area_px_c) > 0.35 * float(H * W):
                continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        pad_c = max(6, int(round(0.25 * max(bw, bh))))
        ry0, rx0 = max(0, y0 - pad_c), max(0, x0 - pad_c)
        ry1, rx1 = min(H, y0 + bh + pad_c), min(W, x0 + bw + pad_c)
        comp_roi = (lbls[ry0:ry1, rx0:rx1] == cid)
        other_roi = (m[ry0:ry1, rx0:rx1] & (~comp_roi))
        sup_roi = sup[ry0:ry1, rx0:rx1] & (~(cv2.dilate(other_roi.astype(np.uint8), k3) > 0))
        pre_roi = pre_peel_mask[ry0:ry1, rx0:rx1] if (pre_peel_mask is not None and pre_peel_mask.shape == (H, W)) else None
        healed_roi, chg, h_cnt = _heal_roi_mask(comp_roi, sup_roi, pre_roi, enforce_single_cc=True)
        if chg:
            out[ry0:ry1, rx0:rx1] = (out[ry0:ry1, rx0:rx1] & (~comp_roi)) | healed_roi
            healed_components += 1
            healed_holes += h_cnt
            added_px_total += int((healed_roi & (~comp_roi)).sum())

    return out, {
        "healed_components": int(healed_components),
        "added_px": int(added_px_total),
        "healed_holes": int(healed_holes),
    }


def harden_stack_for_mat_peel(masks_b2f, colors_b2f, bondings, ppm, pen_draw_paths=None,
                              min_neck_mm=1.4, min_layer_area_mm2=25.0, min_layer_max_w_mm=2.2,
                              protect_top_layers=0, protect_bboxes_px=None,
                              multipiece_layer_indices=None, hero_bboxes_px=None,
                              support_layer_indices=None, text_layer_idx=None,
                              layer_names=None, glitter_layer_indices=None,
                              palette_finishes=None, style_profile="classic",
                              amodal_protected_indices=None, true_aperture_bboxes_px=None,
                              layer_metadata=None, layer_meta=None):
    """Prune ghost layers and surgically thicken only sub-threshold bridge necks inside base_sheet."""
    eff_style = str(style_profile or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    n_orig = len(masks_b2f)
    H, W = masks_b2f[0].shape
    base_sheet = masks_b2f[0]
    meta_src = layer_metadata if layer_metadata is not None else layer_meta
    amodal_orig_set = {int(i) for i in (amodal_protected_indices or ()) if 0 <= int(i) < n_orig}
    if isinstance(meta_src, (list, tuple)):
        for _mi, _md in enumerate(meta_src):
            if 0 <= _mi < n_orig and isinstance(_md, dict):
                if bool(_md.get("amodal_completed")) or str(_md.get("support_mode") or "") in ("amodal_base", "occluded_subpart"):
                    amodal_orig_set.add(_mi)
    mp_orig_set = {int(i) for i in (multipiece_layer_indices or ()) if 0 <= int(i) < n_orig}
    text_orig_set = set()
    if text_layer_idx is not None and 0 <= int(text_layer_idx) < n_orig:
        text_orig_set.add(int(text_layer_idx))
    if layer_names:
        for _li, _ln in enumerate(layer_names):
            if 0 <= _li < n_orig and any(
                tok in str(_ln or "").lower() for tok in ("text", "letter", "banner", "greeting")
            ):
                text_orig_set.add(_li)

    protect_zone = np.zeros((H, W), dtype=bool)
    for bx1, by1, bx2, by2 in (protect_bboxes_px or []):
        x1, y1 = max(0, int(bx1) - 2), max(0, int(by1) - 2)
        x2, y2 = min(W, int(bx2) + 2), min(H, int(by2) + 2)
        if x2 > x1 and y2 > y1:
            protect_zone[y1:y2, x1:x2] = True

    parsed_t_ap_orig = []
    for _ap_rec in (true_aperture_bboxes_px or ()):
        if isinstance(_ap_rec, dict):
            _bpx = _ap_rec.get("bbox_px") if _ap_rec.get("bbox_px") is not None else _ap_rec.get("bbox")
            _rz = int(_ap_rec.get("reveals_z_idx", 0))
            _xyxy = str(_ap_rec.get("coord_order") or "").strip().lower() == "xyxy"
        elif isinstance(_ap_rec, (list, tuple)) and len(_ap_rec) == 4:
            _bpx = _ap_rec
            _rz = 0
            _xyxy = False
        else:
            continue
        if not isinstance(_bpx, (list, tuple)) or len(_bpx) != 4:
            continue
        try:
            _vals = [int(round(float(v))) for v in _bpx]
        except (TypeError, ValueError):
            continue
        if _xyxy:
            _ax1, _ay1, _ax2, _ay2 = _vals
        else:
            _ay1, _ax1, _ay2, _ax2 = _vals
        _ax1, _ay1 = max(0, _ax1 - 1), max(0, _ay1 - 1)
        _ax2, _ay2 = min(W, _ax2 + 1), min(H, _ay2 + 1)
        if _ax2 > _ax1 and _ay2 > _ay1:
            parsed_t_ap_orig.append((_rz, _ax1, _ay1, _ax2, _ay2))

    hero_boxes_norm = []
    hero_zone = np.zeros((H, W), dtype=bool)
    for bx1, by1, bx2, by2 in (hero_bboxes_px or []):
        x1, y1 = max(0, int(bx1)), max(0, int(by1))
        x2, y2 = min(W, int(bx2)), min(H, int(by2))
        if x2 > x1 and y2 > y1:
            hero_boxes_norm.append((x1, y1, x2, y2))
            hero_zone[y1:y2, x1:x2] = True

    is_framed_base = bool(
        base_sheet[0, 0] and base_sheet[0, -1] and base_sheet[-1, 0] and base_sheet[-1, -1]
    )

    def _is_frame_anchored_mask(mask_b):
        """Return True when mask_b is a framed scenery sheet anchored to >=3 outer perimeter borders."""
        if not is_framed_base:
            return False
        bcov = (
            float(mask_b[0, :].mean()),
            float(mask_b[-1, :].mean()),
            float(mask_b[:, 0].mean()),
            float(mask_b[:, -1].mean()),
        )
        return sum(1 for c in bcov if c >= 0.80) >= 3

    # Phase A: Prune ghost/confetti interior layers and track index remapping for Joy Pen layers
    kept_indices = [0]
    pruned_layers = []
    top_cutoff = n_orig - max(0, int(protect_top_layers))
    for k in range(1, n_orig):
        if k >= top_cutoff:
            kept_indices.append(k)
            continue
        mk = masks_b2f[k].astype(np.uint8)
        area_mm2 = float(mk.sum()) / (ppm * ppm)
        max_w_mm = 2.0 * float(cv2.distanceTransform(mk, cv2.DIST_L2, 5).max()) / ppm if mk.any() else 0.0
        if k in amodal_orig_set and area_mm2 > 0.0:
            kept_indices.append(k)
            continue
        if k in text_orig_set:
            eff_min_area = 1.40
            eff_min_w = 1.20
        elif k in mp_orig_set:
            eff_min_area = 6.0
            eff_min_w = 2.0
        else:
            eff_min_area = min_layer_area_mm2
            eff_min_w = min_layer_max_w_mm
        if area_mm2 < eff_min_area or max_w_mm < eff_min_w:
            pruned_layers.append({"orig_idx": k, "area_mm2": round(area_mm2, 1), "max_w_mm": round(max_w_mm, 2)})
        else:
            kept_indices.append(k)

    old_to_new = {old_i: new_i for new_i, old_i in enumerate(kept_indices)}
    amodal_new_set = {old_to_new[i] for i in amodal_orig_set if i in old_to_new}
    parsed_t_ap_cur = [
        (
            old_to_new[rz] if rz in old_to_new else max([old_to_new[o] for o in old_to_new if o <= rz] or [0]),
            ax1, ay1, ax2, ay2,
        )
        for rz, ax1, ay1, ax2, ay2 in parsed_t_ap_orig
    ]

    def _ap_zone_for_layer(layer_idx):
        if not parsed_t_ap_cur:
            return None
        ap_z = None
        for rz_c, ax1, ay1, ax2, ay2 in parsed_t_ap_cur:
            if int(layer_idx) > int(rz_c):
                if ap_z is None:
                    ap_z = np.zeros((H, W), dtype=bool)
                ap_z[ay1:ay2, ax1:ax2] = True
        return ap_z

    mp_new_set = {old_to_new[i] for i in mp_orig_set if i in old_to_new}
    text_new_set = {old_to_new[i] for i in text_orig_set if i in old_to_new}
    glitter_orig_set = {int(i) for i in (glitter_layer_indices or ()) if 0 <= int(i) < n_orig}
    if isinstance(palette_finishes, dict):
        fin_norm = {str(hk).strip().upper(): str(fv).strip().lower() for hk, fv in palette_finishes.items()}
        for _gi, _gc in enumerate(colors_b2f):
            if fin_norm.get(str(_gc or "").strip().upper()) == "glitter":
                glitter_orig_set.add(_gi)
    glitter_new_set = {old_to_new[i] for i in glitter_orig_set if i in old_to_new}
    cur_layer_min_neck_mm = min(float(min_neck_mm), 1.0)
    kept_orig_idxs = list(kept_indices)
    new_masks = [masks_b2f[i].copy() for i in kept_indices]
    new_colors = [colors_b2f[i] for i in kept_indices]
    new_bondings = [bondings[i] for i in kept_indices]

    new_pen = []
    for p in (pen_draw_paths or []):
        h_idx = int(p["host_layer_idx"])
        if h_idx in old_to_new:
            pc = dict(p)
            pc["host_layer_idx"] = old_to_new[h_idx]
            new_pen.append(pc)

    # Phase B: Multi-Scale [1.20mm visible, 1.40mm hidden] Non-Destructive Bridge-Neck Reinforcement
    k_diam = max(3, int(round(min_neck_mm * ppm)) | 1)
    k_check = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam, k_diam))
    # Exact 1.16-1.20mm symmetric disk probe nudges 1.00-1.12mm boundary necks above 1.14mm (safe at ppm=10/20/40)
    k_vis_d = max(3, int(math.ceil(min(min_neck_mm, 1.16) * ppm)))
    _yy_v, _xx_v = np.ogrid[:k_vis_d, :k_vis_d]
    _cv = (k_vis_d - 1) / 2.0
    k_vis_disk = (((_xx_v - _cv) ** 2 + (_yy_v - _cv) ** 2) <= (k_vis_d / 2.0) ** 2).astype(np.uint8)
    k_fuzz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_3x3 = np.ones((3, 3), dtype=np.uint8)
    thick_line = max(4, int(round((min_neck_mm + 0.25) * ppm)))
    thick_vis_line = max(4, int(math.ceil(min(min_neck_mm, 1.20) * ppm)))
    k_tendril_d = max(3, int(round(0.85 * ppm)) | 1)
    k_tendril = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_tendril_d, k_tendril_d))
    min_major_lobe_px = max(16, int(round(8.0 * ppm * ppm)))
    max_sharp_tip_px = max(4.0, 2.2 * ppm)

    def _open_vis_disk(m_u8):
        """Zero-shift symmetric disk opening supporting even pixel diameters (e.g. 6 px = 1.20 mm at 5 ppm)."""
        er = cv2.erode(
            m_u8, k_vis_disk, anchor=(k_vis_d // 2, k_vis_d // 2),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        )
        op = cv2.dilate(
            er, k_vis_disk, anchor=((k_vis_d - 1) // 2, (k_vis_d - 1) // 2),
            borderType=cv2.BORDER_CONSTANT, borderValue=0,
        )
        return (op & (m_u8 > 0)).astype(np.uint8)

    def _prune_dangling_tendrils(m_u8, extra_protect=None):
        """Trim sub-0.85mm dangling AA halo ribbons & <8mm^2 pinched micro-beads while preserving full bridge chains."""
        eff_prot = (protect_zone | extra_protect) if extra_protect is not None else protect_zone
        opened_t = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_tendril)
        n_o, cc_o, st_o, _ = cv2.connectedComponentsWithStats(opened_t, connectivity=8)
        if n_o <= 1:
            return m_u8
        major_ids = {lbl for lbl in range(1, n_o) if int(st_o[lbl, cv2.CC_STAT_AREA]) >= min_major_lobe_px}
        if not major_ids:
            return m_u8
        major_mask = np.isin(cc_o, list(major_ids))
        micro_mask = (opened_t > 0) & (~major_mask)
        # Inspect connected components of ALL non-major pixels (thin + micro_mask TOGETHER!) so multi-segment bridge chains
        # connecting two major lobes (e.g. astronaut torso -> legs) are 100% preserved!
        non_major = (m_u8 > 0) & (~major_mask)
        if not non_major.any():
            return m_u8

        dist_major = cv2.distanceTransform((~major_mask).astype(np.uint8), cv2.DIST_L2, 5)
        n_t, cc_t = cv2.connectedComponents(non_major.astype(np.uint8), connectivity=8)
        out_m = major_mask.copy()
        for tl in range(1, n_t):
            tm = cc_t == tl
            if (tm & eff_prot).any():
                out_m |= tm
                continue
            touch = cv2.dilate(tm.astype(np.uint8), k_3x3) > 0
            hit_major = set(np.unique(cc_o[touch]).tolist()) & major_ids
            if len(hit_major) >= 2:
                # True structural bridge chain between two major lobes: KEEP!
                out_m |= tm
                continue
            # Preserve short crisp polygon corners (<=2.2mm from major lobe and not carrying a detached micro-bead)
            has_micro = bool((tm & micro_mask).any())
            if (not has_micro) and float(dist_major[tm].max()) <= max_sharp_tip_px:
                out_m |= tm
        if eff_prot.any():
            out_m |= (m_u8 > 0) & eff_prot
        return out_m.astype(np.uint8)

    def _color_lab_vec(col):
        """Return float32 CIELAB 3-vector (L* in [0,100], a*, b*) for a hex color string or RGB sequence."""
        try:
            if isinstance(col, str):
                h = col.strip().lstrip("#")
                if len(h) == 3:
                    h = "".join(c * 2 for c in h)
                if len(h) != 6:
                    return np.array([50.0, 0.0, 0.0], dtype=np.float32)
                r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
            else:
                r, g, b = int(col[0]), int(col[1]), int(col[2])
            rgb = np.array([[[r, g, b]]], dtype=np.float32) / 255.0
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[0, 0].astype(np.float32)
        except Exception:
            return np.array([50.0, 0.0, 0.0], dtype=np.float32)

    def _color_lightness_lab(col):
        """Return CIELAB L* in [0, 100] for a hex color string or RGB sequence."""
        return float(_color_lab_vec(col)[0])

    k_win_rim_r = max(1, int(round(0.85 * float(ppm))))
    k_win_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_win_rim_r + 1, 2 * k_win_rim_r + 1))

    def _detect_protected_window_cutouts(orig_list, labs_list, k_idx, min_width_mm=1.15, min_area_mm2=2.0, max_area_mm2=450.0):
        """Detect clean intentional architectural window and high-contrast hero cutouts (>= 2.0 mm^2, >= 1.15 mm wide)."""
        win_void = np.zeros((H, W), dtype=bool)
        win_rim = np.zeros((H, W), dtype=bool)
        mk_b = orig_list[k_idx]
        if not mk_b.any():
            return win_void, win_rim
        inv_u8 = (~mk_b).astype(np.uint8)
        n_v, cc_v, st_v, _ = cv2.connectedComponentsWithStats(
            np.pad(inv_u8, 1, mode="constant", constant_values=1), connectivity=4
        )
        if n_v <= 2:
            return win_void, win_rim
        ext_v = int(cc_v[0, 0])
        cc_v = cc_v[1:-1, 1:-1]
        p2_f = max(float(ppm) * float(ppm), 1e-6)
        min_px = max(8, int(round(float(min_area_mm2) * p2_f)))
        max_px = min(int(round(float(max_area_mm2) * p2_f)), int(round(0.12 * float(H * W))))
        k_lab = labs_list[k_idx]
        # Precompute topmost visible backing sheet under k_idx for contrast / luminous-glow check
        under_idx = np.full((H, W), -1, dtype=np.int16)
        for j in range(0, k_idx):
            under_idx[orig_list[j]] = j
        for lb in range(1, n_v):
            if lb == ext_v:
                continue
            area_px = int(st_v[lb, cv2.CC_STAT_AREA])
            if area_px < min_px or area_px > max_px:
                continue
            x0 = max(0, int(st_v[lb, cv2.CC_STAT_LEFT]) - 1)
            y0 = max(0, int(st_v[lb, cv2.CC_STAT_TOP]) - 1)
            bw = int(st_v[lb, cv2.CC_STAT_WIDTH])
            bh = int(st_v[lb, cv2.CC_STAT_HEIGHT])
            sub = (cc_v[y0 : y0 + bh, x0 : x0 + bw] == lb).astype(np.uint8)
            dt = cv2.distanceTransform(np.pad(sub, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            max_w_mm = 2.0 * float(dt.max()) / max(float(ppm), 1e-6)
            if max_w_mm < float(min_width_mm):
                continue
            extent = float(area_px) / max(1.0, float(bw * bh))
            # Check if aligned over z=0/z=1 luminous/contrasting backing sheet or compact facade cutout
            u_sub = under_idx[y0 : y0 + bh, x0 : x0 + bw][sub > 0]
            valid_u = u_sub[u_sub >= 0]
            backed_glow = False
            if len(valid_u) >= int(0.75 * area_px):
                dom_j = int(np.bincount(valid_u).argmax())
                de_j = float(np.linalg.norm(labs_list[dom_j] - k_lab))
                if dom_j <= 1 and (float(labs_list[dom_j][0]) >= 58.0 or de_j >= 14.0):
                    backed_glow = True
                elif de_j >= 20.0 and (area_px >= int(round(2.0 * p2_f))):
                    backed_glow = True
                elif de_j >= 16.0 and extent >= 0.35 and area_px >= int(round(6.0 * p2_f)):
                    backed_glow = True
            is_std_win = (area_px >= int(round(8.0 * p2_f))) and (max_w_mm >= 2.2)
            if backed_glow or (is_std_win and extent >= 0.42):
                win_void[y0 : y0 + bh, x0 : x0 + bw] |= (sub > 0)
        if win_void.any():
            win_rim = (cv2.dilate(win_void.astype(np.uint8), k_win_rim) > 0) & mk_b
        return win_void, win_rim

    r_audit_px = 0.50 * min(float(min_neck_mm), 1.0) * float(ppm)
    min_er_lobe_h_px = max(4, int(round(0.25 * ppm * ppm)))
    min_pinch_seed_h_px = max(1, int(round(0.03 * ppm * ppm)))

    def _probe_open_or_pinch(m_u8_cur, pass_mode, target_neck_mm=None):
        """Return (opened, n_o, cc_o, st_o, is_eroded_pinch) across hidden (1.4mm), vis (1.2mm), and exact audit scales."""
        if pass_mode == "audit_1mm":
            dist_a = cv2.distanceTransform(
                np.pad(m_u8_cur, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            # At coarse ~5ppm raster grids, +0.5px inflates 1.00mm diameter to ~1.20mm and hides 1.01-1.18mm knobs;
            # use exact r_audit_px (and r_audit_px - 0.15px for <=6ppm) so sub-1.05mm necks are always bridged!
            eff_a_mm = float(target_neck_mm) if target_neck_mm is not None else float(cur_layer_min_neck_mm)
            eff_r_a = 0.50 * eff_a_mm * float(ppm) if (target_neck_mm is not None or float(cur_layer_min_neck_mm) > 1.0) else r_audit_px
            er_thresh_a = (
                max(1.5, eff_r_a if (target_neck_mm is not None and float(target_neck_mm) >= 1.20) else (eff_r_a - (0.15 if ppm <= 6.0 else 0.0)))
                if ppm < 10.0
                else (eff_r_a + 0.5)
            )
            er_open_a = (dist_a >= er_thresh_a).astype(np.uint8)
            n_eo_a = (
                (cv2.connectedComponents(er_open_a, connectivity=8)[0] - 1)
                if cv2.countNonZero(er_open_a) > 0
                else 0
            )
            if n_eo_a <= 1:
                return m_u8_cur, 2 if n_eo_a == 1 else 1, None, None, False
            d_a = cv2.distanceTransform((er_open_a == 0).astype(np.uint8), cv2.DIST_L2, 5)
            opened = ((d_a <= eff_r_a) & (m_u8_cur > 0)).astype(np.uint8)
            n_o, cc_o, st_o, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
            if n_o > 2:
                return opened, n_o, cc_o, st_o, False
            er_pinch_a = (dist_a >= min(eff_r_a, er_thresh_a)).astype(np.uint8)
            n_ep, cc_ep, st_ep, _ = cv2.connectedComponentsWithStats(er_pinch_a, connectivity=8)
            if n_ep > 2:
                eo_vals = cc_ep[er_open_a > 0]
                if eo_vals.size > 0:
                    counts = np.bincount(eo_vals, minlength=n_ep)
                    sig_ep = [el for el in range(1, n_ep) if int(counts[el]) >= min_pinch_seed_h_px]
                    if len(sig_ep) > 1:
                        cc_clean = np.zeros_like(cc_ep)
                        st_clean = np.zeros((len(sig_ep) + 1, st_ep.shape[1]), dtype=st_ep.dtype)
                        for new_lbl, old_lbl in enumerate(sig_ep, start=1):
                            cc_clean[cc_ep == old_lbl] = new_lbl
                            st_clean[new_lbl] = st_ep[old_lbl]
                        return opened, len(sig_ep) + 1, cc_clean, st_clean, True
            return opened, n_o, cc_o, st_o, False

        is_vis = (pass_mode == "vis") or (eff_style == "contour_relief" and pass_mode == "hidden")
        opened = _open_vis_disk(m_u8_cur) if is_vis else cv2.morphologyEx(m_u8_cur, cv2.MORPH_OPEN, k_check)
        n_o, cc_o, st_o, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        if n_o > 2:
            return opened, n_o, cc_o, st_o, False
        if is_vis:
            er_h = cv2.erode(
                m_u8_cur, k_vis_disk, anchor=(k_vis_d // 2, k_vis_d // 2),
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            )
        else:
            er_h = cv2.erode(m_u8_cur, k_check, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        n_e, cc_e, st_e, _ = cv2.connectedComponentsWithStats(er_h, connectivity=8)
        if n_e > 2:
            sig_e = [el for el in range(1, n_e) if int(st_e[el, cv2.CC_STAT_AREA]) >= min_er_lobe_h_px]
            if len(sig_e) > 1:
                cc_clean = np.zeros_like(cc_e)
                st_clean = np.zeros((len(sig_e) + 1, st_e.shape[1]), dtype=st_e.dtype)
                for new_lbl, old_lbl in enumerate(sig_e, start=1):
                    cc_clean[cc_e == old_lbl] = new_lbl
                    st_clean[new_lbl] = st_e[old_lbl]
                return opened, len(sig_e) + 1, cc_clean, st_clean, True
        return opened, n_o, cc_o, st_o, False

    k_stal_d = max(3, int(round(2.2 * float(ppm))) | 1)
    k_stal = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_stal_d, k_stal_d))
    k_fillet_r = max(2, int(round(1.0 * float(ppm))))
    k_fillet = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_fillet_r + 1, 2 * k_fillet_r + 1))

    def _prune_downward_hanging_tabs(m_u8, occ_k, keep_prot, max_frag_mm2=70.0):
        """Prune pre-welded downward-hanging non-hero stalactite tabs (<70 mm^2) dangling into empty clearings."""
        p2_f = max(float(ppm) * float(ppm), 1e-6)
        op = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_stal)
        n_o, cc_o, st_o, cen_o = cv2.connectedComponentsWithStats(op, connectivity=8)
        if n_o <= 2:
            return m_u8
        main_l = 1 + int(np.argmax([int(st_o[c, cv2.CC_STAT_AREA]) for c in range(1, n_o)]))
        neck_pool = (m_u8 > 0) & (op == 0)
        n_n, cc_n = cv2.connectedComponents(neck_pool.astype(np.uint8), connectivity=8)
        remove_mask = np.zeros((H, W), dtype=bool)
        for c in range(1, n_o):
            if c == main_l:
                continue
            area_mm2 = float(st_o[c, cv2.CC_STAT_AREA]) / p2_f
            if area_mm2 >= float(max_frag_mm2):
                continue
            cm = cc_o == c
            if cm[0, :].any() or cm[-1, :].any() or cm[:, 0].any() or cm[:, -1].any():
                continue
            if (cm & keep_prot).any():
                continue
            vis_frac = float((cm & (~occ_k)).sum()) / max(1, int(cm.sum()))
            if vis_frac < 0.50:
                continue
            cm_d = cv2.dilate(cm.astype(np.uint8), k_3x3) > 0
            neck_ids = set(np.unique(cc_n[cm_d]).tolist()) - {0}
            touched_lobes = set()
            neck_ys = []
            neck_xs = []
            leaf_nids = []
            for nid in neck_ids:
                nm = cc_n == nid
                nd = cv2.dilate(nm.astype(np.uint8), k_3x3) > 0
                t_other = set(np.unique(cc_o[nd]).tolist()) - {0, c}
                if main_l in t_other:
                    ny, nx = np.where(nm)
                    neck_ys.extend(ny.tolist())
                    neck_xs.extend(nx.tolist())
                if t_other <= {main_l}:
                    leaf_nids.append(nid)
                touched_lobes |= t_other
            if touched_lobes != {main_l} or not neck_ys:
                continue
            cy_lobe, cx_lobe = float(cen_o[c, 1]), float(cen_o[c, 0])
            cy_neck, cx_neck = float(np.mean(neck_ys)), float(np.mean(neck_xs))
            dy_drop = cy_lobe - cy_neck
            dx_off = abs(cx_lobe - cx_neck)
            if dy_drop <= 0.5 * float(ppm) or dy_drop < 0.7 * dx_off:
                continue
            ys_c, xs_c = np.where(cm)
            y_bot = int(ys_c.max()) + 1
            bx_cols = xs_c[ys_c >= y_bot - 3]
            if len(bx_cols) == 0:
                continue
            bx0, bx1 = int(bx_cols.min()), int(bx_cols.max()) + 1
            below = m_u8[min(H, y_bot) : min(H, y_bot + max(2, int(round(1.5 * float(ppm))))), bx0:bx1]
            if below.any():
                continue
            branch = cm.copy()
            for nid in leaf_nids:
                branch |= (cc_n == nid)
            if (branch & keep_prot).any():
                continue
            remove_mask |= branch
        if not remove_mask.any():
            return m_u8
        cand = (m_u8 > 0) & (~remove_mask)
        if not cand.any():
            return m_u8
        cand_keep = _keep_largest_cc(cand)
        if (keep_prot & (m_u8 > 0) & (~cand_keep)).any():
            return m_u8
        return cand_keep.astype(np.uint8)

    def _choose_tapered_bridge_endpoints(sp, mp, is_frame_anchored, allow_vis):
        """Pick shortest lateral/grounded bridge endpoints, strongly penalizing downward-hanging vertical stalactites."""
        dy = sp[:, None, 0].astype(np.float32) - mp[None, :, 0].astype(np.float32)
        dx = sp[:, None, 1].astype(np.float32) - mp[None, :, 1].astype(np.float32)
        dist_mm = np.hypot(dy, dx) / max(float(ppm), 1e-6)
        if is_frame_anchored and allow_vis:
            # Penalize hanging straight DOWN from above (main above sub: dy > 0 and |dy| > 1.15*|dx|)
            down_stal = (dy > 0.0) & (np.abs(dy) > 1.15 * np.abs(dx))
            lateral_ok = (dist_mm <= 4.0) & ((np.abs(dx) >= np.abs(dy)) | (dy <= 0.0))
            score = dist_mm + np.where(down_stal, 2.5, 0.0) - np.where(lateral_ok, 0.5, 0.0)
            si, mi = np.unravel_index(int(np.argmin(score)), score.shape)
        else:
            si, mi = np.unravel_index(int(np.argmin(dist_mm)), dist_mm.shape)
        return int(sp[si, 0]), int(sp[si, 1]), int(mp[mi, 0]), int(mp[mi, 1]), float(dist_mm[si, mi])

    def _paint_tapered_bridge(m_u8, x1, y1, x2, y2, thickness_px, clip_env):
        """Stamp a bridge strut with smooth concave fillets at its endpoints instead of a blunt square tab."""
        line_vis = np.zeros((H, W), dtype=np.uint8)
        cv2.line(line_vis, (x1, y1), (x2, y2), 1, thickness=thickness_px)
        add_vis = (line_vis > 0) & (~(m_u8 > 0)) & clip_env
        if not add_vis.any():
            return False
        m_u8[add_vis] = 1
        # Gently fillet both bridge junctions so the tab tapers smoothly into the silhouette
        end_roi = np.zeros((H, W), dtype=np.uint8)
        cv2.circle(end_roi, (x1, y1), k_fillet_r + 1, 1, thickness=-1)
        cv2.circle(end_roi, (x2, y2), k_fillet_r + 1, 1, thickness=-1)
        ys_e, xs_e = np.nonzero(end_roi)
        if len(ys_e) > 0:
            ey0 = max(0, int(ys_e.min()) - k_fillet_r - 2)
            ey1 = min(H, int(ys_e.max()) + k_fillet_r + 3)
            ex0 = max(0, int(xs_e.min()) - k_fillet_r - 2)
            ex1 = min(W, int(xs_e.max()) + k_fillet_r + 3)
            sub_cl = cv2.morphologyEx(m_u8[ey0:ey1, ex0:ex1], cv2.MORPH_CLOSE, k_fillet) > 0
            fil_add = sub_cl & (m_u8[ey0:ey1, ex0:ex1] == 0) & (end_roi[ey0:ey1, ex0:ex1] > 0) & clip_env[ey0:ey1, ex0:ex1]
            if fil_add.any():
                m_u8[ey0:ey1, ex0:ex1][fil_add] = 1
        return True

    def _reinforce_bridges(m_u8, occ_k, support_env, max_iters, allow_vis_env=None, prev_host_env=None,
                           win_protect=None, is_frame_anchored=False, extra_protect=None):
        nonlocal reinforced_count
        # Hidden corridor lies strictly underneath upper foreground layers (above_union) -> 0 visible foreground bleed!
        hidden_env = occ_k & base_sheet & (~protect_zone)
        vis_env = allow_vis_env if allow_vis_env is not None else (support_env & (~protect_zone))
        has_win_p = win_protect is not None and bool(np.any(win_protect))
        win_safe_vis = (vis_env & (~win_protect)) if has_win_p else vis_env
        prev_vis_env = (vis_env & prev_host_env) if prev_host_env is not None else None
        prev_win_safe = (prev_vis_env & (~win_protect)) if (prev_vis_env is not None and has_win_p) else prev_vis_env
        full_vis_env = support_env & (~protect_zone)
        keep_prot = protect_zone | hero_zone | (extra_protect if extra_protect is not None else np.zeros((H, W), dtype=bool))
        p2_f = max(float(ppm) * float(ppm), 1e-6)
        min_bridge_frag_mm2 = 70.0

        # Prune small (<70 mm^2) detached non-hero fragments floating over open background on frame_anchored layers
        # instead of shooting ugly blunt bridge tabs across open snow/water!
        if is_frame_anchored:
            n_raw, cc_raw, st_raw, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
            if n_raw > 2:
                main_raw = 1 + int(np.argmax([int(st_raw[c, cv2.CC_STAT_AREA]) for c in range(1, n_raw)]))
                pruned_raw = False
                for c in range(1, n_raw):
                    if c == main_raw:
                        continue
                    c_area_mm2 = float(st_raw[c, cv2.CC_STAT_AREA]) / p2_f
                    if c_area_mm2 >= min_bridge_frag_mm2:
                        continue
                    cm = cc_raw == c
                    if cm[0, :].any() or cm[-1, :].any() or cm[:, 0].any() or cm[:, -1].any():
                        continue
                    if (cm & keep_prot).any():
                        continue
                    vis_f = float((cm & (~occ_k)).sum()) / max(1, int(cm.sum()))
                    if vis_f >= 0.35:
                        m_u8[cm] = 0
                        pruned_raw = True
                if pruned_raw and cv2.countNonZero(m_u8) == 0:
                    return m_u8

        for pass_mode in ("hidden", "vis", "audit_1mm"):
            for _ in range(max_iters):
                opened, n_o, cc_o, st_o, is_er_pinch = _probe_open_or_pinch(m_u8, pass_mode)
                if n_o <= 2:
                    break
                # On frame_anchored layers, prune small (<70 mm^2) non-hero leaf fragments floating over open
                # snow/sky/water BEFORE shooting visible bridges or bloating downward stalactite tabs!
                if is_frame_anchored:
                    areas_p = [int(st_o[lbl, cv2.CC_STAT_AREA]) for lbl in range(1, n_o)]
                    main_p = 1 + int(np.argmax(areas_p))
                    neck_pool_p = (m_u8 > 0) & (opened == 0)
                    n_np, cc_np = cv2.connectedComponents(neck_pool_p.astype(np.uint8), connectivity=8)
                    pruned_leaf = False
                    for lbl in range(1, n_o):
                        if lbl == main_p:
                            continue
                        sub_px = int(st_o[lbl, cv2.CC_STAT_AREA])
                        sub_mm2 = float(sub_px) / p2_f
                        if sub_mm2 >= min_bridge_frag_mm2:
                            continue
                        sub_m = cc_o == lbl
                        if sub_m[0, :].any() or sub_m[-1, :].any() or sub_m[:, 0].any() or sub_m[:, -1].any():
                            continue
                        if (sub_m & keep_prot).any():
                            continue
                        vis_f = float((sub_m & (~occ_k)).sum()) / max(1, sub_px)
                        if vis_f < 0.35:
                            continue
                        sub_d = cv2.dilate(sub_m.astype(np.uint8), k_3x3) > 0
                        nids = set(np.unique(cc_np[sub_d]).tolist()) - {0}
                        touched_other = set()
                        leaf_nids = []
                        for nid in nids:
                            nm = cc_np == nid
                            nd = cv2.dilate(nm.astype(np.uint8), k_3x3) > 0
                            t_o = set(np.unique(cc_o[nd]).tolist()) - {0, lbl}
                            if t_o <= {main_p}:
                                leaf_nids.append(nid)
                            touched_other |= t_o
                        if not (touched_other <= {main_p}):
                            continue
                        branch = sub_m.copy()
                        for nid in leaf_nids:
                            branch |= (cc_np == nid)
                        if (branch & keep_prot).any():
                            continue
                        cand_m = (m_u8 > 0) & (~branch)
                        if not cand_m.any():
                            continue
                        cand_keep = _keep_largest_cc(cand_m)
                        lost_px = int((m_u8 > 0).sum()) - int(cand_keep.sum())
                        max_loss = max(int(round(2.8 * sub_px)), sub_px + int(round(18.0 * p2_f)))
                        if lost_px <= max_loss and not (keep_prot & (m_u8 > 0) & (~cand_keep)).any():
                            m_u8 = cand_keep.astype(np.uint8)
                            pruned_leaf = True
                    if pruned_leaf:
                        continue

                reinforced_count += 1
                # Keep the wide 1.4mm hidden pass strictly inside hidden_env (invisible from front);
                # visible widening runs ONLY in "vis" (<=1.20mm) and "audit_1mm" (1.00mm) passes so sleek spars never bloat!
                allow_vis = pass_mode != "hidden"
                progressed = False
                if not is_er_pinch:
                    necks = ((m_u8 > 0) & (opened == 0)).astype(np.uint8)
                    n_n, cc_n = cv2.connectedComponents(necks, connectivity=8)
                    bridge_mask = np.zeros((H, W), dtype=np.uint8)
                    for nl in range(1, n_n):
                        nm = (cc_n == nl).astype(np.uint8)
                        touch = cv2.dilate(nm, k_3x3) > 0
                        if len(set(np.unique(cc_o[touch]).tolist()) - {0}) >= 2:
                            bridge_mask |= nm
                    if bridge_mask.any():
                        # First thicken strictly underneath upper layers (invisible from front, zero alien color rim halos!)
                        thick_hid = (cv2.dilate(bridge_mask, k_check) > 0) & hidden_env & (~(m_u8 > 0))
                        if thick_hid.any():
                            m_u8[thick_hid] = 1
                            progressed = True
                            opened, n_o, cc_o, st_o, is_er_pinch = _probe_open_or_pinch(m_u8, pass_mode)
                            if n_o <= 2:
                                break
                        if n_o > 2 and allow_vis and (not progressed):
                            # Gate visible dilation strictly to pixels where local width is genuinely < min(min_neck_mm, 1.25)
                            dist_cur = cv2.distanceTransform(
                                np.pad(m_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                            )[1:-1, 1:-1]
                            vis_cap_r = 0.5 * max(
                                min(float(min_neck_mm), 1.25),
                                1.38 if float(cur_layer_min_neck_mm) >= 1.35 else 0.0,
                            ) * float(ppm)
                            thin_bridge = ((bridge_mask > 0) & (dist_cur < vis_cap_r)).astype(np.uint8)
                            seed_b = thin_bridge if thin_bridge.any() else bridge_mask
                            # Prefer widening outside clean window interiors first, then immediate host prev_m
                            dil_b = (cv2.dilate(seed_b, k_3x3) > 0) & (~(m_u8 > 0))
                            thick_prev_s = (dil_b & prev_win_safe) if prev_win_safe is not None else np.zeros((H, W), dtype=bool)
                            thick_vis = (
                                thick_prev_s
                                if thick_prev_s.any()
                                else ((dil_b & win_safe_vis) if (dil_b & win_safe_vis).any() else (
                                    (dil_b & prev_vis_env) if (prev_vis_env is not None and (dil_b & prev_vis_env).any()) else (dil_b & vis_env)
                                ))
                            )
                            if thick_vis.any():
                                m_u8[thick_vis] = 1
                                progressed = True
                                continue
                if progressed:
                    continue

                if n_o > 2:
                    areas = [st_o[lbl, cv2.CC_STAT_AREA] for lbl in range(1, n_o)]
                    main_lbl = 1 + int(np.argmax(areas))
                    main_mask = (cc_o == main_lbl) & (~protect_zone)
                    if not main_mask.any():
                        main_mask = (cc_o == main_lbl)
                    main_occ = main_mask & occ_k
                    main_pts = np.argwhere(main_occ if main_occ.any() else main_mask)
                    mp = main_pts[::max(1, len(main_pts) // 250)]
                    drew_any = False
                    for lbl in range(1, n_o):
                        if lbl == main_lbl:
                            continue
                        sub_mask = (cc_o == lbl)
                        sub_occ = sub_mask & occ_k
                        sub_pts = np.argwhere(sub_occ if sub_occ.any() else sub_mask)
                        sp = sub_pts[::max(1, len(sub_pts) // 120)]
                        y1, x1, y2, x2, span_mm = _choose_tapered_bridge_endpoints(
                            sp, mp, is_frame_anchored=is_frame_anchored, allow_vis=allow_vis
                        )
                        line_hid = np.zeros((H, W), dtype=np.uint8)
                        cv2.line(line_hid, (x1, y1), (x2, y2), 1, thickness=thick_line)
                        new_line_full = (line_hid > 0) & (~(m_u8 > 0)) & full_vis_env
                        new_line_hid = (line_hid > 0) & (~(m_u8 > 0)) & hidden_env
                        # Route full-width bridge strictly inside hidden_env when >=80% fits under upper layers
                        if new_line_hid.any() and int(new_line_hid.sum()) >= int(0.80 * max(1, int(new_line_full.sum()))):
                            m_u8[new_line_hid] = 1
                            drew_any = True
                        elif allow_vis:
                            # Never stamp a long (>4.0 mm) downward-hanging vertical stalactite into an empty clearing
                            # on a frame_anchored layer for a non-hero fragment!
                            is_long_down_stal = (
                                is_frame_anchored
                                and span_mm > 4.0
                                and (y2 < y1)
                                and (abs(y1 - y2) > 1.2 * abs(x1 - x2))
                                and (not (sub_mask & keep_prot).any())
                                and (float(st_o[lbl, cv2.CC_STAT_AREA]) / p2_f < 120.0)
                            )
                            if is_long_down_stal:
                                cand_m = (m_u8 > 0) & (~sub_mask)
                                if cand_m.any():
                                    cand_k_pr = _keep_largest_cc(cand_m)
                                    if not (keep_prot & (m_u8 > 0) & (~cand_k_pr)).any():
                                        m_u8 = cand_k_pr.astype(np.uint8)
                                        drew_any = True
                                        continue
                            # Keep visible uncovered bridge strictly minimal (<=1.25mm), gently tapered, and never across protected windows!
                            line_vis = np.zeros((H, W), dtype=np.uint8)
                            cv2.line(line_vis, (x1, y1), (x2, y2), 1, thickness=thick_vis_line)
                            if has_win_p and bool(((line_vis > 0) & win_protect).any()):
                                add_safe = (line_vis > 0) & (~(m_u8 > 0)) & win_safe_vis
                                if add_safe.any():
                                    m_u8[add_safe] = 1
                                    drew_any = True
                                else:
                                    rim_grow = (cv2.dilate(m_u8, k_3x3) > 0) & (~(m_u8 > 0)) & (line_vis > 0) & vis_env
                                    if rim_grow.any():
                                        m_u8[rim_grow] = 1
                                        drew_any = True
                            else:
                                if _paint_tapered_bridge(m_u8, x1, y1, x2, y2, thick_vis_line, vis_env):
                                    drew_any = True
                    if not drew_any:
                        break
        return m_u8

    k_slit_d = max(3, int(round(0.48 * float(ppm))) | 1)
    k_slit = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_slit_d, k_slit_d))
    k_4n = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    # R5#2: sealed design voids >= feat_px (the 1.2mm^2 significance floor of the web healer below) come back
    # cut-safe wide with >= web_mm webs; leftover < speck_px holes fill
    feat_px = max(4, int(round(1.2 * float(ppm) * float(ppm))))
    speck_px = max(1, int(round(0.5 * float(ppm) * float(ppm))))
    min_void_w_px = max(k_slit_d, int(math.ceil(0.5 * float(ppm))))
    web_mm = 1.24
    web_r = 0.5 * web_mm * float(ppm)
    web_er_thr = max(1.5, web_r - (0.15 if ppm <= 6.0 else 0.0)) if ppm < 10.0 else (web_r + 0.5)
    web_pad = int(math.ceil(2.0 * web_r)) + 8

    def _web_hazards(m_c):
        """(fg pieces, web_mm-opened pieces, web_mm ring-pinch tears) of a local crop."""
        n_fg = cv2.connectedComponents(m_c, connectivity=8)[0] - 1
        dist = cv2.distanceTransform(np.pad(m_c, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        er = (dist >= web_er_thr).astype(np.uint8)
        if not er.any():
            return n_fg, 0, 0
        op = ((cv2.distanceTransform((er == 0).astype(np.uint8), cv2.DIST_L2, 5) <= web_r) & (m_c > 0)).astype(np.uint8)
        n_op = cv2.connectedComponents(op, connectivity=8)[0] - 1
        tears = _find_bg_void_merges(m_c, op, ppm, min_void_mm2=1.2, pad=6)[0]
        return n_fg, n_op, tears

    def _resealed_frac(m_c, void_c):
        """Fraction of void_c the sub-kerf slit close would seal again in m_c."""
        return int(((cv2.morphologyEx(m_c, cv2.MORPH_CLOSE, k_slit) > 0) & void_c).sum()) / max(1, int(void_c.sum()))

    def _crop_box(ys, xs):
        return (max(0, int(ys.min()) - web_pad), min(H, int(ys.max()) + web_pad + 1),
                max(0, int(xs.min()) - web_pad), min(W, int(xs.max()) + web_pad + 1))

    def _restore_sealed_voids(pre_u8, m_u8, sealed, carve_ok):
        """Re-open design voids (stripes, cutouts) the slit close sealed, widened past the close kernel, if webs stay safe."""
        bg_pre = pre_u8 == 0
        bg_n, bg_cc = cv2.connectedComponents(np.pad(bg_pre.astype(np.uint8), 1, constant_values=1), connectivity=4)
        ext = int(bg_cc[0, 0])
        bg_cc = bg_cc[1:-1, 1:-1]
        cands = []
        # Enclosed voids sealed shut or shrunk below 50% of their original area
        area_pre = np.bincount(bg_cc.ravel(), minlength=bg_n)
        area_now = np.bincount(bg_cc[m_u8 == 0], minlength=bg_n)
        for lb in np.unique(bg_cc[sealed]).tolist():
            if lb != ext and area_pre[lb] >= feat_px and area_now[lb] < 0.5 * area_pre[lb]:
                ys, xs = np.nonzero(bg_cc == lb)
                box = _crop_box(ys, xs)
                cands.append((box, bg_cc[box[0]:box[1], box[2]:box[3]] == lb))
        # Bays off the exterior: each sealed run plus its unsealed mouth (1px halo of original void)
        ext_sealed = sealed & (bg_cc == ext)
        if ext_sealed.any():
            grp_n, grp_cc, grp_st, _ = cv2.connectedComponentsWithStats(
                cv2.dilate(ext_sealed.astype(np.uint8), k_3x3), connectivity=8
            )
            for g in range(1, grp_n):
                if int(grp_st[g, cv2.CC_STAT_AREA]) < feat_px:
                    continue
                gx, gy, gw, gh = (int(t) for t in grp_st[g, :4])
                y0, y1, x0, x1 = _crop_box(np.array([gy, gy + gh - 1]), np.array([gx, gx + gw - 1]))
                v = (grp_cc[y0:y1, x0:x1] == g) & (ext_sealed[y0:y1, x0:x1] | bg_pre[y0:y1, x0:x1])
                if int(v.sum()) >= feat_px:
                    cands.append(((y0, y1, x0, x1), v))
        for (y0, y1, x0, x1), v in sorted(cands, key=lambda c: -int(c[1].sum())):
            before = m_u8[y0:y1, x0:x1]
            ok_c = carve_ok[y0:y1, x0:x1] & (before > 0)
            r = v & (ok_c | (before == 0))
            if int(r.sum()) < feat_px:
                continue
            after = before.copy()
            after[r] = 0
            # Widen until the slit close no longer re-seals it (>= max(close kernel, 0.5mm) wide): never a slit
            for _ in range(min_void_w_px):
                if _resealed_frac(after, r) <= 0.15:
                    break
                grown = r | ((cv2.dilate(r.astype(np.uint8), k_4n) > 0) & ok_c)
                if int(grown.sum()) == int(r.sum()):
                    break
                r = grown
                after = before.copy()
                after[r] = 0
            if _resealed_frac(after, r) > 0.15:
                continue
            # Webs >= web_mm: no new fracture, neck pinch, or ring-pinch tear in the neighbourhood
            if all(a <= b for a, b in zip(_web_hazards(after), _web_hazards(before))):
                m_u8[y0:y1, x0:x1] = after
        return m_u8

    def _purge_void_specks(m_u8, fill_env):
        """Fill enclosed < speck_px holes lying wholly inside fill_env (stray dots no blade can weed)."""
        n_v, cc_v, st_v, _ = cv2.connectedComponentsWithStats(
            np.pad((m_u8 == 0).astype(np.uint8), 1, constant_values=1), connectivity=4
        )
        ext = int(cc_v[0, 0])
        cc_v = cc_v[1:-1, 1:-1]
        for lb in range(1, n_v):
            if lb == ext or int(st_v[lb, cv2.CC_STAT_AREA]) >= speck_px:
                continue
            x, y, w, h = (int(t) for t in st_v[lb, :4])
            v = cc_v[y - 1:y - 1 + h, x - 1:x - 1 + w] == lb
            if bool(np.all(fill_env[y - 1:y - 1 + h, x - 1:x - 1 + w][v])):
                m_u8[y - 1:y - 1 + h, x - 1:x - 1 + w][v] = 1
        return m_u8

    k_horiz_1x3 = np.array([[1, 1, 1]], dtype=np.uint8)
    k_vert_3x1 = np.array([[1], [1], [1]], dtype=np.uint8)
    k_mul_close_d = max(3, int(round(1.22 * float(ppm))) | 1)
    k_mul_close = cv2.getStructuringElement(cv2.MORPH_RECT, (k_mul_close_d, k_mul_close_d))

    def _dissolve_uncuttable_window_mullions(m_u8, orig_list, labs_list, k_idx, keep_prot):
        """Merge tiny luminous sub-panes separated by un-cuttable <1.2 mm cross-mullions into crisp single windows."""
        if k_idx < 1 or not np.any(m_u8):
            return m_u8
        inv_u8 = (m_u8 == 0).astype(np.uint8)
        n_v, cc_v, st_v, _ = cv2.connectedComponentsWithStats(
            np.pad(inv_u8, 1, mode="constant", constant_values=1), connectivity=4
        )
        if n_v <= 3:
            return m_u8
        ext_v = int(cc_v[0, 0])
        cc_v = cc_v[1:-1, 1:-1]
        p2_f = max(float(ppm) * float(ppm), 1e-6)
        k_lab = labs_list[k_idx]
        under_idx = np.full((H, W), -1, dtype=np.int16)
        for j in range(0, k_idx):
            under_idx[orig_list[j]] = j

        # Group tiny luminous sub-panes by their backing sheet index (dom_j <= 1)
        by_backing = {}
        for lb in range(1, n_v):
            if lb == ext_v:
                continue
            area_mm2 = float(st_v[lb, cv2.CC_STAT_AREA]) / p2_f
            if area_mm2 < 0.35 or area_mm2 >= 7.5:
                continue
            x0 = max(0, int(st_v[lb, cv2.CC_STAT_LEFT]) - 1)
            y0 = max(0, int(st_v[lb, cv2.CC_STAT_TOP]) - 1)
            bw = int(st_v[lb, cv2.CC_STAT_WIDTH])
            bh = int(st_v[lb, cv2.CC_STAT_HEIGHT])
            sub = (cc_v[y0 : y0 + bh, x0 : x0 + bw] == lb).astype(np.uint8)
            dt = cv2.distanceTransform(np.pad(sub, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            max_w_mm = 2.0 * float(dt.max()) / max(float(ppm), 1e-6)
            if max_w_mm >= 2.05 and area_mm2 >= 5.0:
                continue
            u_sub = under_idx[y0 : y0 + bh, x0 : x0 + bw][sub > 0]
            u_sub = u_sub[u_sub >= 0]
            if len(u_sub) < int(0.75 * int(st_v[lb, cv2.CC_STAT_AREA])):
                continue
            dom_j = int(np.bincount(u_sub).argmax())
            de_j = float(np.linalg.norm(labs_list[dom_j] - k_lab))
            if dom_j <= 1 and (float(labs_list[dom_j][0]) >= 58.0 or de_j >= 16.0):
                by_backing.setdefault(dom_j, []).append(lb)

        if not by_backing:
            return m_u8

        out_u8 = m_u8.copy()
        for dom_j, lbs_list in by_backing.items():
            if len(lbs_list) < 2:
                continue
            panes_u8 = np.isin(cc_v, lbs_list).astype(np.uint8)
            closed_p = cv2.morphologyEx(panes_u8, cv2.MORPH_CLOSE, k_mul_close)
            n_cl, cc_cl, st_cl, _ = cv2.connectedComponentsWithStats(closed_p, connectivity=8)
            for cl in range(1, n_cl):
                cm = cc_cl == cl
                # Must merge >= 2 distinct tiny sub-panes separated by a sub-1.22 mm mullion
                merged_lbs = set(np.unique(cc_v[cm & (panes_u8 > 0)]).tolist()) - {0}
                if len(merged_lbs) < 2:
                    continue
                if (cm & keep_prot).any():
                    continue
                if not bool(np.all(orig_list[dom_j][cm])):
                    continue
                # Ensure merged opening is a compact architectural window (not bridging far-apart features)
                cx = int(st_cl[cl, cv2.CC_STAT_LEFT])
                cy = int(st_cl[cl, cv2.CC_STAT_TOP])
                cw = int(st_cl[cl, cv2.CC_STAT_WIDTH])
                ch = int(st_cl[cl, cv2.CC_STAT_HEIGHT])
                area_c = float(st_cl[cl, cv2.CC_STAT_AREA]) / p2_f
                extent_c = float(st_cl[cl, cv2.CC_STAT_AREA]) / max(1.0, float(cw * ch))
                if area_c < 5.0 or extent_c < 0.55:
                    continue
                # Fill any leftover top/bottom/side half-mullion nubs inside cm's clean rectangle when nearly rectangular
                cand_win = cm.copy()
                if extent_c >= 0.72:
                    box_m = np.zeros((H, W), dtype=bool)
                    box_m[cy : cy + ch, cx : cx + cw] = True
                    if not (box_m & keep_prot).any() and bool(np.all(orig_list[dom_j][box_m])):
                        # Only square off corners if every added pixel is backed and leaves a safe >= 1.25 mm outer wall
                        cand_win = box_m
                # Verify removing cand_win keeps layer 1-CC and preserves >= 1.25 mm outer/neighboring wall!
                test_u8 = out_u8.copy()
                test_u8[cand_win] = 0
                if int(cv2.connectedComponents(test_u8, connectivity=8)[0] - 1) != 1:
                    continue
                # Check local ring-pinch safety around the merged window (wall >= 1.22 mm)
                ys_w, xs_w = np.nonzero(cand_win)
                pad_c = max(8, int(math.ceil(2.5 * float(ppm))))
                ry0, ry1 = max(0, int(ys_w.min()) - pad_c), min(H, int(ys_w.max()) + pad_c + 1)
                rx0, rx1 = max(0, int(xs_w.min()) - pad_c), min(W, int(xs_w.max()) + pad_c + 1)
                sub_before = out_u8[ry0:ry1, rx0:rx1]
                sub_after = test_u8[ry0:ry1, rx0:rx1]
                _, _, t_b = _web_hazards(sub_before)
                n_fg_a, n_op_a, t_a = _web_hazards(sub_after)
                if n_fg_a == 1 and n_op_a <= 1 and t_a <= t_b:
                    out_u8 = test_u8
        return out_u8

    def _seal_nonglow_noise_pinholes(m_u8, orig_list, labs_list, k_idx, vis_env, win_protect, keep_prot):
        """Seal stray <6.0 mm^2 (or <1.8 mm wide) non-glow noise pinholes on framed scenery/water/ground sheets."""
        if k_idx < 2 or not np.any(m_u8) or not np.any(vis_env):
            return m_u8
        inv_u8 = (m_u8 == 0).astype(np.uint8)
        n_v, cc_v, st_v, _ = cv2.connectedComponentsWithStats(
            np.pad(inv_u8, 1, mode="constant", constant_values=1), connectivity=4
        )
        if n_v <= 2:
            return m_u8
        ext_v = int(cc_v[0, 0])
        cc_v = cc_v[1:-1, 1:-1]
        p2_f = max(float(ppm) * float(ppm), 1e-6)
        has_win_p = win_protect is not None and bool(np.any(win_protect))
        under_idx = np.full((H, W), -1, dtype=np.int16)
        for j in range(0, k_idx):
            under_idx[orig_list[j]] = j
        z0_is_luminous = float(labs_list[0][0]) >= 65.0
        n_int_holes_ge22 = sum(
            1
            for lb2 in range(1, n_v)
            if lb2 != ext_v and (float(st_v[lb2, cv2.CC_STAT_AREA]) / p2_f) >= 2.2
        )

        out_u8 = m_u8.copy()
        for lb in range(1, n_v):
            if lb == ext_v:
                continue
            area_px = int(st_v[lb, cv2.CC_STAT_AREA])
            area_mm2 = float(area_px) / p2_f
            if area_mm2 >= 8.5:
                continue
            x0 = max(0, int(st_v[lb, cv2.CC_STAT_LEFT]) - 1)
            y0 = max(0, int(st_v[lb, cv2.CC_STAT_TOP]) - 1)
            bw = int(st_v[lb, cv2.CC_STAT_WIDTH])
            bh = int(st_v[lb, cv2.CC_STAT_HEIGHT])
            sub = (cc_v[y0 : y0 + bh, x0 : x0 + bw] == lb)
            if (sub & keep_prot[y0 : y0 + bh, x0 : x0 + bw]).any():
                continue
            if has_win_p and (sub & win_protect[y0 : y0 + bh, x0 : x0 + bw]).any():
                continue
            dt = cv2.distanceTransform(
                np.pad(sub.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            max_w_mm = 2.0 * float(dt.max()) / max(float(ppm), 1e-6)
            if not (area_mm2 < 6.0 or max_w_mm < 1.8):
                continue
            u_sub = under_idx[y0 : y0 + bh, x0 : x0 + bw][sub]
            u_sub = u_sub[u_sub >= 0]
            if len(u_sub) > 0:
                dom_u = int(np.bincount(u_sub).argmax())
                # Preserve intentional luminous z=0 cutouts (stars, lit windows, sun glints)
                if dom_u == 0 and z0_is_luminous:
                    continue
                # Preserve multi-hole geometric star/snowflake/filigree cutouts (>= 2.8 mm^2, >= 1.25 mm wide)
                # over a strongly contrasting backing layer (dE >= 22.0) when >= 3 patterned holes exist!
                if n_int_holes_ge22 >= 3 and area_mm2 >= 2.8 and max_w_mm >= 1.25:
                    if float(np.linalg.norm(labs_list[dom_u] - labs_list[k_idx])) >= 22.0:
                        continue
            fill_sub = sub & vis_env[y0 : y0 + bh, x0 : x0 + bw]
            if int(fill_sub.sum()) >= int(0.85 * max(1, area_px)):
                out_u8[y0 : y0 + bh, x0 : x0 + bw][fill_sub] = 1
        return out_u8

    def _detect_diecut_protected_cells(orig_list, k_idx, min_area_mm2=2.2, min_width_mm=1.15):
        """Detect clean lower-color patterned cells (>= 2.2 mm^2, >= 1.15 mm wide) on multi-cell aperture layers (>= 4 holes)."""
        cell_union = np.zeros((H, W), dtype=bool)
        cell_records = []
        if k_idx < 1:
            return cell_union, cell_records
        mk_b = orig_list[k_idx]
        if not mk_b.any():
            return cell_union, cell_records
        inv_u8 = (~mk_b).astype(np.uint8)
        n_v, cc_v, st_v, _ = cv2.connectedComponentsWithStats(
            np.pad(inv_u8, 1, mode="constant", constant_values=1), connectivity=4
        )
        if n_v - 2 < 4:
            return cell_union, cell_records
        ext_v = int(cc_v[0, 0])
        cc_v = cc_v[1:-1, 1:-1]
        p2_f = max(float(ppm) * float(ppm), 1e-6)
        min_px = max(8, int(round(float(min_area_mm2) * p2_f)))
        below_any = np.zeros((H, W), dtype=bool)
        for j in range(0, k_idx):
            below_any |= orig_list[j]
        for lb in range(1, n_v):
            if lb == ext_v:
                continue
            area_px = int(st_v[lb, cv2.CC_STAT_AREA])
            if area_px < min_px:
                continue
            x0 = max(0, int(st_v[lb, cv2.CC_STAT_LEFT]) - 1)
            y0 = max(0, int(st_v[lb, cv2.CC_STAT_TOP]) - 1)
            bw = int(st_v[lb, cv2.CC_STAT_WIDTH])
            bh = int(st_v[lb, cv2.CC_STAT_HEIGHT])
            sub = (cc_v[y0 : y0 + bh, x0 : x0 + bw] == lb).astype(np.uint8)
            dt = cv2.distanceTransform(np.pad(sub, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            max_w_mm = 2.0 * float(dt.max()) / max(float(ppm), 1e-6)
            if max_w_mm < float(min_width_mm):
                continue
            if int((below_any[y0 : y0 + bh, x0 : x0 + bw] & (sub > 0)).sum()) < int(0.50 * area_px):
                continue
            cell_records.append((y0, y0 + bh, x0, x0 + bw, sub > 0, area_px, dt))
            cell_union[y0 : y0 + bh, x0 : x0 + bw] |= (sub > 0)
        return cell_union, cell_records

    def _clamp_addition_for_cells(m_u8_cur, add_mask, cell_records, min_retain_frac=0.55):
        """Clamp pixel additions so no protected >=12 mm^2 die-cut colored cell collapses below 55% of its original area."""
        if not cell_records or not add_mask.any():
            return add_mask
        out_add = add_mask.copy()
        for y0, y1, x0, x1, sub_c, orig_px, dt_c in cell_records:
            add_s = out_add[y0:y1, x0:x1] & sub_c
            if not add_s.any():
                continue
            cur_open = sub_c & (m_u8_cur[y0:y1, x0:x1] == 0)
            cur_rem = int(cur_open.sum())
            min_keep = int(math.ceil(float(min_retain_frac) * float(orig_px)))
            add_on_open = add_s & cur_open
            add_cnt = int(add_on_open.sum())
            if (cur_rem - add_cnt) >= min_keep:
                continue
            budget = max(0, cur_rem - min_keep)
            if budget <= 0:
                out_add[y0:y1, x0:x1][add_s] = False
                continue
            # Retain only rim-adjacent rib widening pixels (smallest interior distance into cell) within budget
            ay, ax = np.nonzero(add_on_open)
            dists = dt_c[ay, ax]
            order = np.argsort(dists)
            drop_idx = order[budget:]
            out_add[y0:y1, x0:x1][ay[drop_idx], ax[drop_idx]] = False
        return out_add

    def _window_preserving_web_dilate(web_px, m_u8_cur, win_protect, cc_b_crop=None, lbs=None, ext_lbl=-1):
        """Thicken thin straight window mullions uniformly along their axis while never filling curved web bounding boxes."""
        if win_protect is None or not bool(np.any(win_protect)):
            return (cv2.dilate(web_px, k_3x3) > 0) & (m_u8_cur == 0)
        touches_win = bool(((cv2.dilate(web_px, k_3x3) > 0) & win_protect).any())
        if not touches_win:
            return (cv2.dilate(web_px, k_3x3) > 0) & (m_u8_cur == 0)
        ys_w, xs_w = np.nonzero(web_px)
        if len(ys_w) == 0:
            return np.zeros((H, W), dtype=bool)
        bw = int(xs_w.max()) - int(xs_w.min()) + 1
        bh = int(ys_w.max()) - int(ys_w.min()) + 1
        web_area = int(len(ys_w))
        max_bar_px = max(4, int(math.ceil(1.6 * float(ppm))))
        fill_ratio = float(web_area) / max(1.0, float(bw * bh))
        # Determine mullion orientation directly from the two merging interior voids when available
        axis_hint = None
        if cc_b_crop is not None and lbs is not None:
            int_lbs = [lb for lb in lbs if lb != ext_lbl]
            if len(int_lbs) >= 2:
                vy0, vx0 = np.nonzero(cc_b_crop == int_lbs[0])
                vy1, vx1 = np.nonzero(cc_b_crop == int_lbs[1])
                if len(vy0) > 0 and len(vy1) > 0:
                    dx_v = abs(float(vx0.mean()) - float(vx1.mean()))
                    dy_v = abs(float(vy0.mean()) - float(vy1.mean()))
                    if dx_v >= 1.15 * dy_v:
                        axis_hint = "vertical"
                    elif dy_v >= 1.15 * dx_v:
                        axis_hint = "horizontal"
        # Only use straight-bar axis extension when web_px is genuinely a narrow linear bar (never a wide curved rib bbox!)
        is_vert_mullion = (
            bw <= max_bar_px
            and fill_ratio >= 0.40
            and ((axis_hint == "vertical") or (axis_hint is None and bh >= max(3, int(round(1.3 * bw)))))
        )
        is_horiz_mullion = (
            bh <= max_bar_px
            and fill_ratio >= 0.40
            and ((axis_hint == "horizontal") or (axis_hint is None and bw >= max(3, int(round(1.3 * bh)))))
        )

        # Straight vertical mullion between side-by-side windows: widen uniformly left/right along solid mullion pixels only
        if is_vert_mullion:
            y0_m, y1_m = int(ys_w.min()), int(ys_w.max())
            x0_m, x1_m = int(xs_w.min()), int(xs_w.max())
            while y0_m > 0 and bool(m_u8_cur[y0_m - 1, x0_m : x1_m + 1].any()) and bool(win_protect[y0_m - 1, max(0, x0_m - 2) : min(W, x1_m + 3)].any()):
                y0_m -= 1
            while y1_m + 1 < H and bool(m_u8_cur[y1_m + 1, x0_m : x1_m + 1].any()) and bool(win_protect[y1_m + 1, max(0, x0_m - 2) : min(W, x1_m + 3)].any()):
                y1_m += 1
            span = np.zeros((H, W), dtype=np.uint8)
            span[y0_m : y1_m + 1, x0_m : x1_m + 1] = m_u8_cur[y0_m : y1_m + 1, x0_m : x1_m + 1]
            dil_h = (cv2.dilate(span, k_horiz_1x3) > 0) & (m_u8_cur == 0)
            if dil_h.any():
                return dil_h
        # Straight horizontal sill/transom between stacked windows: widen uniformly up/down along solid bar pixels only
        elif is_horiz_mullion:
            y0_m, y1_m = int(ys_w.min()), int(ys_w.max())
            x0_m, x1_m = int(xs_w.min()), int(xs_w.max())
            while x0_m > 0 and bool(m_u8_cur[y0_m : y1_m + 1, x0_m - 1].any()) and bool(win_protect[max(0, y0_m - 2) : min(H, y1_m + 3), x0_m - 1].any()):
                x0_m -= 1
            while x1_m + 1 < W and bool(m_u8_cur[y0_m : y1_m + 1, x1_m + 1].any()) and bool(win_protect[max(0, y0_m - 2) : min(H, y1_m + 3), x1_m + 1].any()):
                x1_m += 1
            span = np.zeros((H, W), dtype=np.uint8)
            span[y0_m : y1_m + 1, x0_m : x1_m + 1] = m_u8_cur[y0_m : y1_m + 1, x0_m : x1_m + 1]
            dil_v = (cv2.dilate(span, k_vert_3x1) > 0) & (m_u8_cur == 0)
            if dil_v.any():
                return dil_v
        return (cv2.dilate(web_px, k_4n) > 0) & (m_u8_cur == 0)

    def _heal_void_webs_and_slits(m_u8, occ_k, support_env, allow_vis_env=None, prev_host_env=None,
                                  mono_prot=None, win_protect=None, cell_records=None):
        """Heal sub-min_neck_mm cardstock webs separating voids (R3#1) and sub-kerf <0.48mm void slits (R3#2)."""
        nonlocal reinforced_count
        hidden_env = occ_k & base_sheet & (~protect_zone)
        vis_env = allow_vis_env if allow_vis_env is not None else (support_env & (~protect_zone))
        has_win_p = win_protect is not None and bool(np.any(win_protect))
        has_cells = bool(cell_records)
        slit_vis_env = (vis_env & (~win_protect)) if has_win_p else vis_env
        prev_vis_env = (vis_env & prev_host_env) if prev_host_env is not None else None
        carve_prot = protect_zone | (mono_prot if mono_prot is not None else np.zeros((H, W), dtype=bool))

        # 1) Close sub-kerf hairline void slits (<=0.45mm wide) strictly OUTSIDE clean protected window/cell cutouts,
        # without blunting shallow <= 3px exterior corners, leaf serrations, or inter-ornament gaps!
        if slit_vis_env.any():
            closed_s = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k_slit)
            slit_fill_raw = (closed_s > 0) & (m_u8 == 0) & slit_vis_env
            slit_fill = np.zeros_like(slit_fill_raw)
            if slit_fill_raw.any():
                _, bg_cc_sl = cv2.connectedComponents(
                    np.pad((m_u8 == 0).astype(np.uint8), 1, constant_values=1), connectivity=4
                )
                ext_sl = int(bg_cc_sl[0, 0])
                bg_cc_sl = bg_cc_sl[1:-1, 1:-1]
                n_sf, cc_sf, st_sf, _ = cv2.connectedComponentsWithStats(slit_fill_raw.astype(np.uint8), connectivity=8)
                min_ext_slit_span = max(4, int(round(0.8 * float(ppm))))
                for s_lb in range(1, n_sf):
                    s_area = int(st_sf[s_lb, cv2.CC_STAT_AREA])
                    s_w = int(st_sf[s_lb, cv2.CC_STAT_WIDTH])
                    s_h = int(st_sf[s_lb, cv2.CC_STAT_HEIGHT])
                    if s_area >= 4 and max(s_w, s_h) >= min_ext_slit_span:
                        slit_fill |= (cc_sf == s_lb)
                        continue
                    sx0 = max(0, int(st_sf[s_lb, cv2.CC_STAT_LEFT]) - 1)
                    sy0 = max(0, int(st_sf[s_lb, cv2.CC_STAT_TOP]) - 1)
                    sx1 = min(W, int(st_sf[s_lb, cv2.CC_STAT_LEFT]) + s_w + 1)
                    sy1 = min(H, int(st_sf[s_lb, cv2.CC_STAT_TOP]) + s_h + 1)
                    sub_sf = (cc_sf[sy0:sy1, sx0:sx1] == s_lb).astype(np.uint8)
                    sub_dil = cv2.dilate(sub_sf, k_3x3) > 0
                    sub_bg = bg_cc_sl[sy0:sy1, sx0:sx1][sub_dil]
                    if np.any((sub_bg > 0) & (sub_bg != ext_sl)):
                        slit_fill[sy0:sy1, sx0:sx1] |= (sub_sf > 0)
            if has_cells and slit_fill.any():
                slit_fill = _clamp_addition_for_cells(m_u8, slit_fill, cell_records)
            if slit_fill.any():
                pre_u8 = m_u8.copy()
                m_u8[slit_fill] = 1
                m_u8 = _restore_sealed_voids(pre_u8, m_u8, slit_fill, slit_vis_env & ~occ_k & ~carve_prot)
            m_u8 = _purge_void_specks(m_u8, slit_vis_env)

        # 2) Detect and heal loop/ring-pinch webs (bg_after < bg_before) at exact-EDT scales.
        # On die-cut stained-glass aperture layers (>=5 holes), widen thin <1.0mm ribs symmetrically by only the
        # exact deficit needed while clamping hole shrinkage so no >=12 mm^2 cell collapses below 55% of its area!
        pad = 6
        max_seal_px = max(6, int(round(1.8 * float(ppm) * float(ppm))))
        web_scales = (
            (min(float(min_neck_mm), 1.12), min(float(min_neck_mm), 1.05))
            if has_cells
            else (
                (max(1.38, float(cur_layer_min_neck_mm)), 1.35)
                if float(cur_layer_min_neck_mm) >= 1.35
                else (min(max(float(min_neck_mm), 1.18), 1.24), min(float(min_neck_mm), 1.08))
            )
        )
        for target_web_mm in web_scales:
            r_w = 0.50 * target_web_mm * float(ppm)
            er_thr = max(1.5, r_w - (0.15 if ppm <= 6.0 else 0.0)) if ppm < 10.0 else (r_w + 0.5)
            for it_w in range(6):
                if not _has_sig_interior_void(m_u8, ppm, min_void_mm2=1.2, pad=2):
                    break
                dist_w = cv2.distanceTransform(
                    np.pad(m_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                er_w = (dist_w >= er_thr).astype(np.uint8)
                if cv2.countNonZero(er_w) == 0:
                    break
                d_w = cv2.distanceTransform((er_w == 0).astype(np.uint8), cv2.DIST_L2, 5)
                op_w = ((d_w <= r_w) & (m_u8 > 0)).astype(np.uint8)
                tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_bg_void_merges(
                    m_u8, op_w, ppm, min_void_mm2=1.2, pad=pad
                )
                if tears == 0:
                    er_p = (dist_w >= min(r_w, er_thr)).astype(np.uint8)
                    if cv2.countNonZero(er_p) > 0:
                        tears, merges, cc_b, cc_a, ext_lbl, st_b = _find_bg_void_merges(
                            m_u8, er_p, ppm, min_void_mm2=1.2, pad=pad
                        )
                        op_w = er_p
                if tears == 0 or not merges:
                    break

                reinforced_count += 1
                progressed = False
                cc_b_crop = cc_b[pad:-pad, pad:-pad]
                cc_a_crop = cc_a[pad:-pad, pad:-pad]

                for la, lbs in merges:
                    lbs_set = set(lbs)
                    web_loc = _extract_local_ring_pinch_web(
                        m_u8, op_w, [(la, lbs)], cc_b_crop, cc_a_crop, float(target_web_mm) * float(ppm), ext_lbl
                    )
                    if not web_loc.any():
                        continue
                    web_px = web_loc.astype(np.uint8)

                    # Strategy 1 (preferred): thicken torn web uniformly (no hourglass notches or cell collapse!)
                    if it_w < 5:
                        if has_cells:
                            # Symmetric exact-deficit widening for thin <1.05mm stained-glass inter-cell ribs
                            neck_mm = 2.0 * float(dist_w[web_loc].min()) / max(float(ppm), 1e-6)
                            deficit_r_mm = max(0.0, (max(1.05, float(target_web_mm)) - neck_mm) * 0.5)
                            step_r_px = max(1, min(int(math.ceil(deficit_r_mm * float(ppm))), max(1, int(round(0.35 * float(ppm))))))
                            thin_web = (web_loc & (dist_w < r_w)).astype(np.uint8)
                            seed_w = thin_web if thin_web.any() else web_px
                            if step_r_px <= 1:
                                dil_w = (cv2.dilate(seed_w, k_4n) > 0) & (m_u8 == 0)
                            else:
                                k_sym = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * step_r_px + 1, 2 * step_r_px + 1))
                                dil_w = (cv2.dilate(seed_w, k_sym) > 0) & (m_u8 == 0)
                        else:
                            dil_w = _window_preserving_web_dilate(
                                web_px, m_u8, win_protect, cc_b_crop=cc_b_crop, lbs=lbs, ext_lbl=ext_lbl
                            )
                        add_hid = dil_w & hidden_env
                        if has_cells and add_hid.any():
                            add_hid = _clamp_addition_for_cells(m_u8, add_hid, cell_records)
                        if add_hid.any():
                            m_u8[add_hid] = 1
                            progressed = True
                            continue
                        add_prev = (dil_w & prev_vis_env) if prev_vis_env is not None else np.zeros((H, W), dtype=bool)
                        add_vis = add_prev if add_prev.any() else (dil_w & vis_env)
                        if has_cells and add_vis.any():
                            add_vis = _clamp_addition_for_cells(m_u8, add_vis, cell_records)
                        if add_vis.any():
                            m_u8[add_vis] = 1
                            progressed = True
                            continue

                    # Strategy 2 (fallback ONLY when web thickening couldn't progress): seal genuinely tiny <=5mm^2 dust voids
                    # NEVER seal a protected intentional window cutout or >=12 mm^2 stained-glass cell!
                    non_ext = [lb for lb in lbs if lb != ext_lbl]
                    non_ext.sort(key=lambda lb: int(st_b[lb, cv2.CC_STAT_AREA]))
                    sealed_any = False
                    for v_lb in non_ext:
                        v_area = int(st_b[v_lb, cv2.CC_STAT_AREA])
                        if v_area > max_seal_px:
                            continue
                        v_mask = cc_b_crop == v_lb
                        if has_win_p and bool((v_mask & win_protect).any()):
                            continue
                        fill_v = v_mask & vis_env
                        if has_cells and fill_v.any():
                            fill_v = _clamp_addition_for_cells(m_u8, fill_v, cell_records)
                        if int(fill_v.sum()) >= int(0.85 * max(1, int(v_mask.sum()))):
                            m_u8[fill_v] = 1
                            sealed_any = True
                            progressed = True
                            break
                    if sealed_any:
                        continue

                    # Strategy 3: widen torn web further (cell-clamped), or cleanly carve an unprotected non-exterior hairline twig
                    dil_w = (
                        ((cv2.dilate(web_px, k_4n) > 0) & (m_u8 == 0))
                        if has_cells
                        else _window_preserving_web_dilate(
                            web_px, m_u8, win_protect, cc_b_crop=cc_b_crop, lbs=lbs, ext_lbl=ext_lbl
                        )
                    ) & vis_env
                    if has_cells and dil_w.any():
                        dil_w = _clamp_addition_for_cells(m_u8, dil_w, cell_records)
                    if dil_w.any():
                        m_u8[dil_w] = 1
                        progressed = True
                        continue
                    if ext_lbl not in lbs_set and not np.any((web_px > 0) & carve_prot):
                        carve_px = web_px > 0
                        if carve_px.any():
                            test_m = m_u8.copy()
                            test_m[carve_px] = 0
                            if int(cv2.connectedComponents(test_m, connectivity=8)[0] - 1) == 1:
                                m_u8 = test_m
                                progressed = True
                if not progressed:
                    break
        return m_u8

    reinforced_count = 0
    n_new = len(new_masks)
    new_top_cutoff = n_new - max(0, int(protect_top_layers))
    orig_masks = [m.copy() > 0 for m in new_masks]
    # Layer k is stacked on k-1 when >=85% of its original footprint rests on k-1 (True on shadowbox/die-cut; False on LED cutouts)
    is_stacked_prev = [False] * n_new
    for idx_m in range(1, new_top_cutoff):
        cnt_m = int(orig_masks[idx_m].sum())
        if cnt_m > 0:
            ov_m = int((orig_masks[idx_m] & orig_masks[idx_m - 1]).sum())
            is_stacked_prev[idx_m] = (ov_m >= int(0.85 * cnt_m))
    layer_labs = [_color_lab_vec(c) for c in new_colors]
    layer_Ls = [float(v[0]) for v in layer_labs]
    is_led_palette = len(layer_Ls) >= 2 and (max(layer_Ls) - min(layer_Ls)) < 12.0
    k_near_d = max(3, int(round(3.0 * ppm)) | 1)
    k_near_vis = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_near_d, k_near_d))

    # Harden TOP-DOWN so upper foreground layers widen their thin necks first and lower occluded layers route
    # their reinforcements strictly behind above_union (occ_k) with zero visible foreground bleed!
    drop_empty_mp = set()
    hero_iou_rollbacks = 0
    r_pinch_loc = max(1, int(round(0.525 * float(ppm))))
    k_pinch_loc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pinch_loc + 1, 2 * r_pinch_loc + 1))

    def _comp_solidity(bin_u8):
        """Return area / convexHullArea using pure OpenCV contours (1.0 if degenerate)."""
        cnts, _ = cv2.findContours((bin_u8 > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return 1.0
        pts = np.vstack(cnts) if len(cnts) > 1 else cnts[0]
        hull_a = float(cv2.contourArea(cv2.convexHull(pts)))
        if hull_a <= 1.0:
            return 1.0
        return float(cv2.countNonZero(bin_u8)) / hull_a

    def _thicken_spoked_arms_safely(piece_b, allowed_env, excl_other=None, target_min_w_mm=1.28, max_iters=2):
        """Gently widen ONLY genuinely sub-target thin spoked/snowflake arms without melting crisp arms into hexagon lumps."""
        p_u8 = (piece_b > 0).astype(np.uint8)
        orig_sol = _comp_solidity(p_u8)
        max_sol = min(0.68, max(orig_sol + 0.15, 0.54)) if orig_sol <= 0.65 else (orig_sol + 0.08)
        r_tgt_px = 0.50 * float(target_min_w_mm) * max(float(ppm), 1e-6)
        for _ in range(int(max_iters)):
            dt = cv2.distanceTransform(np.pad(p_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            thick_core = cv2.dilate((dt >= r_tgt_px).astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
            thin_px = (p_u8 > 0) & (dt < r_tgt_px) & (~thick_core)
            if not thin_px.any():
                break
            cand_add = (cv2.dilate(thin_px.astype(np.uint8), k_3x3) > 0) & (p_u8 == 0) & allowed_env
            if excl_other is not None:
                cand_add &= ~excl_other
            if not cand_add.any():
                break
            cand = p_u8.copy()
            cand[cand_add] = 1
            if _comp_solidity(cand) > max_sol:
                break
            p_u8 = cand
        # Ensure spoked snowflakes/stars reach >= 1.92 mm max width at center hub so QualityGate (1.8 mm) never drops valid pieces
        if float(target_min_w_mm) >= 1.25:
            dt_hub = cv2.distanceTransform(np.pad(p_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            cur_max_w = 2.0 * float(dt_hub.max()) / max(float(ppm), 1e-6)
            if cur_max_w < 1.92 and dt_hub.max() > 0.5:
                max_hub_sol = min(0.68, max(orig_sol + 0.14, 0.54)) if orig_sol <= 0.65 else (orig_sol + 0.08)
                core = (p_u8 > 0) & (dt_hub >= 0.85 * float(dt_hub.max()))
                if core.any():
                    d_core = cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, 5)
                    hub_tgt_r = 0.50 * 1.94 * max(float(ppm), 1e-6)
                    for scale_r in (1.0, 0.96, 0.92):
                        cand_h_add = (d_core <= (hub_tgt_r * scale_r)) & (p_u8 == 0) & allowed_env
                        if excl_other is not None:
                            cand_h_add &= ~excl_other
                        if not cand_h_add.any():
                            continue
                        cand_h = p_u8.copy()
                        cand_h[cand_h_add] = 1
                        if _comp_solidity(cand_h) > max_hub_sol:
                            continue
                        p_u8 = cand_h
                        break
        return p_u8 > 0

    def _has_fragile_pinch_lt_mm(m_bin, thresh_mm=1.26):
        """Return True when m_bin contains a genuine < thresh_mm pinch neck or sub-threshold break."""
        m_u = (m_bin > 0).astype(np.uint8)
        if not m_u.any():
            return False
        n_before_c = int(cv2.connectedComponents(m_u, connectivity=8)[0] - 1)
        if n_before_c == 0:
            return False
        dt_p = cv2.distanceTransform(
            np.pad(m_u, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
        )[1:-1, 1:-1]
        r_thr = 0.50 * float(thresh_mm) * max(float(ppm), 1e-6)
        er_thr = max(1.5, r_thr if float(thresh_mm) >= 1.20 else (r_thr - (0.15 if ppm <= 6.0 else 0.0))) if ppm < 10.0 else (r_thr + 0.5)
        er_p = (dt_p >= er_thr).astype(np.uint8)
        n_er = int(cv2.connectedComponents(er_p, connectivity=8)[0] - 1) if er_p.any() else 0
        if n_er != n_before_c:
            return True
        return _probe_open_or_pinch(m_u, "audit_1mm", target_neck_mm=float(thresh_mm))[1] > 2

    def _thicken_local_hero_pinches(piece_b, allowed_env, excl_other=None, max_iters=6, target_neck_mm=1.26):
        """Locally thicken ONLY genuine < target_neck_mm pinch necks inside a piece without melting intact contours."""
        p_u8 = (piece_b > 0).astype(np.uint8)
        orig_sol = _comp_solidity(p_u8)
        r_tgt_n = 0.50 * float(target_neck_mm) * max(float(ppm), 1e-6)
        for _ in range(int(max_iters)):
            op_p, n_op_p, cc_op_p, _, is_er_p = _probe_open_or_pinch(
                p_u8, "audit_1mm", target_neck_mm=float(target_neck_mm)
            )
            if n_op_p <= 2:
                break
            necks = ((p_u8 > 0) & ((op_p == 0) | (is_er_p and (cc_op_p == 0)))) if is_er_p else ((p_u8 > 0) & (op_p == 0))
            n_nk, cc_nk = cv2.connectedComponents(necks.astype(np.uint8), connectivity=8)
            pinch_seed = np.zeros_like(p_u8)
            for nl in range(1, n_nk):
                nm = (cc_nk == nl).astype(np.uint8)
                touch = cv2.dilate(nm, k_3x3) > 0
                if len(set(np.unique(cc_op_p[touch]).tolist()) - {0}) >= 2:
                    pinch_seed |= nm
            if not pinch_seed.any() and is_er_p:
                dt_n = cv2.distanceTransform(
                    np.pad(p_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                pinch_seed = ((p_u8 > 0) & (dt_n < r_tgt_n)).astype(np.uint8)
            if not pinch_seed.any():
                break
            # Never dilate across intentional interior holes (>= 2.0 mm^2) inside a patterned piece (e.g. bauble star cutouts)
            inv_ph = (p_u8 == 0).astype(np.uint8)
            nh_ph, lab_ph, st_ph, _ = cv2.connectedComponentsWithStats(inv_ph, connectivity=4)
            prot_holes_p = np.zeros_like(p_u8, dtype=bool)
            min_prot_h_px = 2.0 * (max(float(ppm), 1e-6) ** 2)
            for hpi in range(1, nh_ph):
                if (
                    st_ph[hpi, cv2.CC_STAT_LEFT] == 0
                    or st_ph[hpi, cv2.CC_STAT_TOP] == 0
                    or (st_ph[hpi, cv2.CC_STAT_LEFT] + st_ph[hpi, cv2.CC_STAT_WIDTH]) >= W
                    or (st_ph[hpi, cv2.CC_STAT_TOP] + st_ph[hpi, cv2.CC_STAT_HEIGHT]) >= H
                ):
                    continue
                if float(st_ph[hpi, cv2.CC_STAT_AREA]) >= min_prot_h_px:
                    prot_holes_p |= (lab_ph == hpi)
            add_p = (cv2.dilate(pinch_seed, k_3x3) > 0) & (p_u8 == 0) & allowed_env & (~prot_holes_p)
            if excl_other is not None:
                add_p &= ~excl_other
            if not add_p.any() and eff_style == "contour_relief" and nh_ph > 2:
                # Allow thickening a pinched contour bridge even near >=2.0 mm^2 holes while still protecting >=4.5 mm^2 openings
                prot_holes_rel = np.zeros_like(p_u8, dtype=bool)
                min_prot_rel_px = 4.5 * (max(float(ppm), 1e-6) ** 2)
                for hpi in range(1, nh_ph):
                    if (
                        st_ph[hpi, cv2.CC_STAT_LEFT] == 0
                        or st_ph[hpi, cv2.CC_STAT_TOP] == 0
                        or (st_ph[hpi, cv2.CC_STAT_LEFT] + st_ph[hpi, cv2.CC_STAT_WIDTH]) >= W
                        or (st_ph[hpi, cv2.CC_STAT_TOP] + st_ph[hpi, cv2.CC_STAT_HEIGHT]) >= H
                    ):
                        continue
                    if float(st_ph[hpi, cv2.CC_STAT_AREA]) >= min_prot_rel_px:
                        prot_holes_rel |= (lab_ph == hpi)
                add_p = (cv2.dilate(pinch_seed, k_3x3) > 0) & (p_u8 == 0) & allowed_env & (~prot_holes_rel)
                if excl_other is not None:
                    add_p &= ~excl_other
            if not add_p.any():
                break
            cand_p = p_u8.copy()
            cand_p[add_p] = 1
            # Reject additions that collapse exterior concavity of compact spoked stars/snowflakes into a solid polygon
            if orig_sol <= 0.68 and (float(piece_b.sum()) / max(float(ppm) * float(ppm), 1e-6)) <= 350.0 and _comp_solidity(cand_p) > min(0.69, orig_sol + 0.15):
                break
            p_u8 = cand_p
        return p_u8 > 0

    for k in range(new_top_cutoff - 1, 0, -1):
        cur_layer_min_neck_mm = max(float(min_neck_mm), 1.35) if (k in glitter_new_set) else min(float(min_neck_mm), 1.0)
        if k in mp_new_set:
            is_text_k = k in text_new_set
            # Multi-piece FLAT_GLUE appliqué layer: harden each discrete piece independently
            # without welding pieces together, protecting text punctuation/counters and hero silhouettes!
            mp_u8 = (new_masks[k] > 0).astype(np.uint8)
            n_mp, lab_mp, st_mp, _ = cv2.connectedComponentsWithStats(mp_u8, connectivity=8)
            clean_mp = np.zeros((H, W), dtype=bool)
            p2_k = max(float(ppm) * float(ppm), 1e-6)
            for c_i in range(1, n_mp):
                cm = (lab_mp == c_i).astype(np.uint8)
                area_c = float(st_mp[c_i, cv2.CC_STAT_AREA]) / p2_k
                max_w_c = 2.0 * float(cv2.distanceTransform(cm, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                in_hero_c = bool(hero_zone.any() and ((cm > 0) & hero_zone).any())
                in_inter_c = bool(
                    k >= 2
                    and any(
                        int((orig_masks[j] & (cm > 0)).sum()) >= int(round(0.85 * max(1, int((cm > 0).sum()))))
                        for j in range(1, k)
                    )
                )
                orig_sol_c = _comp_solidity(cm)
                n_cm_holes_pre = int(
                    cv2.connectedComponents(
                        np.pad((cm == 0).astype(np.uint8), 1, mode="constant", constant_values=1),
                        connectivity=4,
                    )[0] - 2
                )
                is_spoked_motif = bool(
                    orig_sol_c <= 0.68
                    and area_c >= 4.0
                    and max_w_c >= 0.72
                    and (n_cm_holes_pre == 0 or (area_c <= 220.0 and max_w_c <= 4.0))
                )
                min_a_c = 1.40 if is_text_k else (4.0 if (in_hero_c or in_inter_c or is_spoked_motif) else 6.0)
                min_w_c = 1.20 if is_text_k else (0.72 if is_spoked_motif else (1.35 if (in_hero_c or in_inter_c) else 1.9))
                excl_o = (cv2.dilate(clean_mp.astype(np.uint8), k_3x3) > 0) if clean_mp.any() else None
                if (
                    not is_text_k
                    and not is_spoked_motif
                    and (in_hero_c or in_inter_c)
                    and 3.0 <= area_c < 12.0
                    and (area_c < 6.45 or max_w_c < 1.95)
                    and max_w_c >= 1.40
                    and orig_sol_c >= 0.65
                    and n_cm_holes_pre == 0
                ):
                    env_dot = base_sheet & (~excl_o if excl_o is not None else base_sheet)
                    dot_u = cm.copy()
                    for _ in range(2):
                        if (float(dot_u.sum()) / p2_k) >= 6.45 and (2.0 * float(cv2.distanceTransform(dot_u, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)) >= 1.95:
                            break
                        nxt_d = (cv2.dilate(dot_u, k_3x3) > 0) & env_dot
                        if not np.any(nxt_d ^ (dot_u > 0)):
                            break
                        dot_u = nxt_d.astype(np.uint8)
                    area_d = float(dot_u.sum()) / p2_k
                    w_d = 2.0 * float(cv2.distanceTransform(dot_u, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                    if area_d >= 6.40 and w_d >= 1.92:
                        cm = dot_u
                        area_c = area_d
                        max_w_c = w_d
                if area_c < min_a_c:
                    continue
                # Text layer punctuation & counter hole exemption:
                # keep punctuation dots (>= 1.40 mm^2, >= 1.20 mm wide) and preserve letter counters >= 1.15 mm^2!
                if is_text_k and max_w_c >= 1.20:
                    if _probe_open_or_pinch(cm, "audit_1mm")[1] <= 2:
                        # Protect interior letter counters >= 1.15 mm^2 from web/slit filling
                        inv_t = (cm == 0).astype(np.uint8)
                        n_ht, lab_ht, st_ht, _ = cv2.connectedComponentsWithStats(inv_t, connectivity=4)
                        counter_prot = np.zeros((H, W), dtype=bool)
                        for hi_t in range(1, n_ht):
                            if (
                                st_ht[hi_t, cv2.CC_STAT_LEFT] == 0
                                or st_ht[hi_t, cv2.CC_STAT_TOP] == 0
                                or (st_ht[hi_t, cv2.CC_STAT_LEFT] + st_ht[hi_t, cv2.CC_STAT_WIDTH]) >= W
                                or (st_ht[hi_t, cv2.CC_STAT_TOP] + st_ht[hi_t, cv2.CC_STAT_HEIGHT]) >= H
                            ):
                                continue
                            if float(st_ht[hi_t, cv2.CC_STAT_AREA]) / p2_k >= 1.15:
                                counter_prot |= (lab_ht == hi_t)
                        fp_t = _heal_void_webs_and_slits(
                            cm,
                            np.zeros((H, W), dtype=bool),
                            (cm > 0) & base_sheet,
                            allow_vis_env=(cm > 0) & base_sheet,
                            win_protect=counter_prot if counter_prot.any() else None,
                        )
                        if counter_prot.any():
                            fp_t[counter_prot] = 0
                        clean_mp |= (fp_t > 0) & base_sheet
                        continue
                # Concave spoked / star / snowflake / thin ribbon protection: gently thicken < 1.32 mm arms
                # WITHOUT running MORPH_CLOSE across exterior V-valleys or erasing delicate arms under MORPH_OPEN!
                if (is_spoked_motif or (in_hero_c and orig_sol_c <= 0.72 and n_cm_holes_pre == 0)) and max_w_c >= 0.72:
                    excl_o = (cv2.dilate(clean_mp.astype(np.uint8), k_3x3) > 0) if clean_mp.any() else None
                    spoked_tgt_mm = min(1.35, max(1.26, float(cur_layer_min_neck_mm)))
                    spoked_h = _thicken_spoked_arms_safely(
                        cm > 0, base_sheet, excl_other=excl_o, target_min_w_mm=spoked_tgt_mm, max_iters=2
                    )
                    spoked_w = 2.0 * float(cv2.distanceTransform(spoked_h.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                    max_spoked_sol = min(0.66, max(orig_sol_c + 0.14, 0.52))
                    if spoked_w >= 1.75 and _probe_open_or_pinch(spoked_h.astype(np.uint8), "audit_1mm")[1] <= 2:
                        clean_mp |= spoked_h & base_sheet
                        continue
                    spoked_p = _thicken_local_hero_pinches(spoked_h, base_sheet, excl_other=excl_o, max_iters=3)
                    spoked_pw = 2.0 * float(cv2.distanceTransform(spoked_p.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                    if (
                        spoked_pw >= 1.75
                        and _comp_solidity(spoked_p.astype(np.uint8)) <= max_spoked_sol
                        and _probe_open_or_pinch(spoked_p.astype(np.uint8), "audit_1mm")[1] <= 2
                    ):
                        clean_mp |= spoked_p & base_sheet
                        continue
                    # Even if narrow snowflake arms remain below 1.05mm, preserve crisp un-melted snowflake rather than
                    # melting it into a solid hexagon via MORPH_CLOSE/MORPH_OPEN!
                    if is_spoked_motif and spoked_w >= 1.65 and int(cv2.connectedComponents(spoked_h.astype(np.uint8), connectivity=8)[0] - 1) == 1:
                        clean_mp |= spoked_h & base_sheet
                        continue
                # Preserve intact crisp shapes verbatim (candles, baubles, ornaments, limbs) when they have
                # zero < 1.26 mm fragile pinches; otherwise apply ROI-local pinch healing before MORPH_OPEN!
                pinch_thr_c = max(1.26, float(cur_layer_min_neck_mm))
                excl_o = (cv2.dilate(clean_mp.astype(np.uint8), k_3x3) > 0) if clean_mp.any() else None
                if max_w_c >= min_w_c and not _has_fragile_pinch_lt_mm(cm, pinch_thr_c):
                    vis_ok = (cm > 0) & base_sheet & (~excl_o if excl_o is not None else base_sheet)
                    fp_clean = _heal_void_webs_and_slits(
                        cm,
                        np.zeros((H, W), dtype=bool),
                        vis_ok,
                        allow_vis_env=vis_ok,
                    )
                    n_fpc, lab_fpc, st_fpc, _ = cv2.connectedComponentsWithStats((fp_clean > 0).astype(np.uint8), connectivity=8)
                    for fc_i in range(1, n_fpc):
                        if float(st_fpc[fc_i, cv2.CC_STAT_AREA]) / p2_k < min_a_c:
                            continue
                        sub_fc = (lab_fpc == fc_i).astype(np.uint8)
                        w_fc = 2.0 * float(cv2.distanceTransform(sub_fc, cv2.DIST_L2, 5).max()) / max(ppm, 1e-6)
                        if w_fc >= min_w_c:
                            clean_mp |= (sub_fc > 0) & base_sheet
                    continue
                if (in_hero_c or area_c >= min_a_c) and max_w_c >= max(min_w_c, 1.25):
                    healed_h = _thicken_local_hero_pinches(cm > 0, base_sheet, excl_other=excl_o, max_iters=6, target_neck_mm=pinch_thr_c)
                    is_audit_1cc = (
                        int(cv2.connectedComponents(healed_h.astype(np.uint8), connectivity=8)[0] - 1) == 1
                        and _probe_open_or_pinch(healed_h.astype(np.uint8), "audit_1mm", target_neck_mm=max(1.06, float(cur_layer_min_neck_mm)))[1] <= 2
                    )
                    if (not _has_fragile_pinch_lt_mm(healed_h, pinch_thr_c)) or (area_c >= 40.0 and is_audit_1cc):
                        vis_h = (healed_h > 0) & base_sheet & (~excl_o if excl_o is not None else base_sheet)
                        fp_h = _heal_void_webs_and_slits(
                            healed_h.astype(np.uint8),
                            np.zeros((H, W), dtype=bool),
                            vis_h,
                            allow_vis_env=vis_h,
                        )
                        n_fph, lab_fph, st_fph, _ = cv2.connectedComponentsWithStats((fp_h > 0).astype(np.uint8), connectivity=8)
                        for fh_i in range(1, n_fph):
                            if float(st_fph[fh_i, cv2.CC_STAT_AREA]) / p2_k < min_a_c:
                                continue
                            sub_fh = (lab_fph == fh_i).astype(np.uint8)
                            w_fh = 2.0 * float(cv2.distanceTransform(sub_fh, cv2.DIST_L2, 5).max()) / max(ppm, 1e-6)
                            if w_fh >= min_w_c:
                                clean_mp |= (sub_fh > 0) & base_sheet
                        continue
                    # Patterned / multi-lobe hero protection: if cm has >= 2 interior cutouts or is a large hero assembly,
                    # widen thin webs cleanly via _heal_void_webs_and_slits instead of shattering with 1.4mm MORPH_OPEN!
                    if n_cm_holes_pre >= 2 or area_c >= 300.0:
                        _, cell_recs_mp = _detect_diecut_protected_cells([base_sheet, cm > 0], 1, min_area_mm2=2.2, min_width_mm=1.12)
                        vis_mp = base_sheet & (~excl_o if excl_o is not None else base_sheet)
                        healed_mp = _heal_void_webs_and_slits(
                            healed_h.astype(np.uint8),
                            np.zeros((H, W), dtype=bool),
                            vis_mp,
                            allow_vis_env=vis_mp,
                            cell_records=cell_recs_mp,
                        )
                        if (
                            int(cv2.connectedComponents(healed_mp, connectivity=8)[0] - 1) == 1
                            and _probe_open_or_pinch(healed_mp, "audit_1mm", target_neck_mm=max(1.06, float(cur_layer_min_neck_mm)))[1] <= 2
                        ):
                            clean_mp |= (healed_mp > 0) & base_sheet
                            continue
                # Open with k_check (min_neck_mm, ~1.4mm) so every surviving discrete piece
                # retains comfortable margin above the 1.0–1.15mm SVG peel audit after RDP vectorization.
                opened_c = cv2.morphologyEx(cm, cv2.MORPH_OPEN, k_check)
                if opened_c.any():
                    n_oc, lab_oc, st_oc, _ = cv2.connectedComponentsWithStats(opened_c, connectivity=8)
                    if n_oc <= 2:
                        cm_clean = (cv2.morphologyEx(cm, cv2.MORPH_CLOSE, k_fuzz) > 0) & base_sheet
                        close_safe_fuzz = (
                            float(cm_clean.sum()) <= 1.16 * max(float(cm.sum()), 1.0)
                            and (orig_sol_c > 0.72 or _comp_solidity(cm_clean.astype(np.uint8)) <= orig_sol_c + 0.08)
                        )
                        if (
                            close_safe_fuzz
                            and int(cv2.connectedComponents(cm_clean.astype(np.uint8), connectivity=8)[0] - 1) == 1
                            and _probe_open_or_pinch(cm_clean.astype(np.uint8), "hidden")[1] <= 2
                            and _probe_open_or_pinch(cm_clean.astype(np.uint8), "audit_1mm")[1] <= 2
                        ):
                            cand_pieces = [cm_clean]
                        else:
                            cand_pieces = [(opened_c > 0) & base_sheet]
                    else:
                        cand_pieces = [((lab_oc == oc_i) & base_sheet) for oc_i in range(1, n_oc)]

                    final_pieces = []
                    for cp in cand_pieces:
                        cp_u8 = cp.astype(np.uint8)
                        if (
                            _probe_open_or_pinch(cp_u8, "hidden")[1] > 2
                            or _probe_open_or_pinch(cp_u8, "audit_1mm")[1] > 2
                        ):
                            sub_op = cv2.morphologyEx(cp_u8, cv2.MORPH_OPEN, k_check)
                            n_so, lab_so, _, _ = cv2.connectedComponentsWithStats(sub_op, connectivity=8)
                            for so_i in range(1, n_so):
                                final_pieces.append(((lab_so == so_i) & base_sheet))
                        else:
                            final_pieces.append(cp)

                    for fp in final_pieces:
                        fp_u8 = fp.astype(np.uint8)
                        fp_sol_pre = _comp_solidity(fp_u8)
                        # If an eroded pinch still exists inside this single piece (two close lobes kissing after MORPH_OPEN),
                        # gently close the internal pinch neck without touching any other piece, or keep only the primary solid lobe.
                        if (
                            _probe_open_or_pinch(fp_u8, "hidden")[1] > 2
                            or _probe_open_or_pinch(fp_u8, "audit_1mm")[1] > 2
                        ):
                            other_excl = (
                                (cv2.dilate(clean_mp.astype(np.uint8), k_check) > 0)
                                if clean_mp.any()
                                else np.zeros((H, W), dtype=bool)
                            )
                            closed_fp = (cv2.morphologyEx(fp_u8, cv2.MORPH_CLOSE, k_check) > 0) & base_sheet & (~other_excl)
                            close_safe_fp = (
                                float(closed_fp.sum()) <= 1.16 * max(float(fp_u8.sum()), 1.0)
                                and (fp_sol_pre > 0.72 or _comp_solidity(closed_fp.astype(np.uint8)) <= fp_sol_pre + 0.08)
                            )
                            if (
                                close_safe_fp
                                and closed_fp.any()
                                and int(cv2.connectedComponents(closed_fp.astype(np.uint8), connectivity=8)[0] - 1) == 1
                                and _probe_open_or_pinch(closed_fp.astype(np.uint8), "hidden")[1] <= 2
                                and _probe_open_or_pinch(closed_fp.astype(np.uint8), "audit_1mm")[1] <= 2
                            ):
                                fp_u8 = closed_fp.astype(np.uint8)
                            else:
                                # Keep largest eroded lobe dilated back inside fp_u8 (guaranteed 0 pinch necks)
                                er_fp = cv2.erode(fp_u8, k_check, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                                n_efp, lab_efp, st_efp, _ = cv2.connectedComponentsWithStats(er_fp, connectivity=8)
                                if n_efp > 1:
                                    best_e = 1 + int(np.argmax([st_efp[ei, cv2.CC_STAT_AREA] for ei in range(1, n_efp)]))
                                    fp_u8 = ((cv2.dilate((lab_efp == best_e).astype(np.uint8), k_check) > 0) & (fp_u8 > 0)).astype(np.uint8)
                        a_fp = float(fp_u8.sum()) / p2_k
                        if a_fp < min_a_c:
                            continue
                        w_fp = 2.0 * float(cv2.distanceTransform(fp_u8, cv2.DIST_L2, 5).max()) / max(ppm, 1e-6)
                        if w_fp < min_w_c:
                            continue
                        fp_u8 = _heal_void_webs_and_slits(
                            fp_u8,
                            np.zeros((H, W), dtype=bool),
                            (fp_u8 > 0) & base_sheet,
                            allow_vis_env=(fp_u8 > 0) & base_sheet,
                        )
                        clean_mp |= (fp_u8 > 0) & base_sheet
                else:
                    # Gently dilate narrow appliqué accent without bridging into already-accepted pieces
                    dil_c = (cv2.dilate(cm, k_fuzz) > 0) & base_sheet
                    if clean_mp.any():
                        dil_c = dil_c & (~(cv2.dilate(clean_mp.astype(np.uint8), k_3x3) > 0))
                    a_dc = float(dil_c.sum()) / p2_k
                    if a_dc >= min_a_c:
                        w_dc = 2.0 * float(cv2.distanceTransform(dil_c.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(ppm, 1e-6)
                        if (
                            w_dc >= min_w_c
                            and _probe_open_or_pinch(dil_c.astype(np.uint8), "hidden")[1] <= 2
                            and _probe_open_or_pinch(dil_c.astype(np.uint8), "audit_1mm")[1] <= 2
                        ):
                            clean_mp |= dil_c
            # Per-hero IoU >= 0.85 rollback guard for multi-piece hero appliqués
            if hero_boxes_norm:
                orig_mp_b = mp_u8 > 0
                for x1, y1, x2, y2 in hero_boxes_norm:
                    b_roi = orig_mp_b[y1:y2, x1:x2]
                    if int(b_roi.sum()) < 25:
                        continue
                    a_roi = clean_mp[y1:y2, x1:x2]
                    iou_h = float((b_roi & a_roi).sum()) / float(max(int((b_roi | a_roi).sum()), 1))
                    if iou_h < 0.85:
                        sub_h = _thicken_local_hero_pinches(
                            b_roi,
                            base_sheet[y1:y2, x1:x2],
                            target_neck_mm=(float(GLITTER_MIN_PEEL_NECK_MM) if k in glitter_new_set else (float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) if eff_style == "contour_relief" else 1.26)),
                        )
                        clean_mp[y1:y2, x1:x2] = sub_h & base_sheet[y1:y2, x1:x2]
                        hero_iou_rollbacks += 1
            if clean_mp.any():
                new_masks[k] = clean_mp
            else:
                drop_empty_mp.add(k)
            continue
        if k in text_new_set:
            # Pre-validated 1-piece stencil text plaque (e.g. welded shadowbox greeting banner): preserve exact
            # letter counters, bridges, and perimeter border without morphological pruning or web over-dilation.
            continue
        m_u8 = new_masks[k].astype(np.uint8)
        occ_k = np.zeros((H, W), dtype=bool)
        for mj in new_masks[k + 1:]:
            occ_k |= (mj > 0)
        # Protect pixels currently in layer k that back finalized upper stacked layers so pruning/fuzz never carves Z-cliffs
        mono_occ_k = np.zeros((H, W), dtype=bool)
        for u in range(k + 1, new_top_cutoff):
            if not is_stacked_prev[u]:
                break
            mono_occ_k |= (new_masks[u] > 0) & (m_u8 > 0)
        prev_m = new_masks[k - 1] > 0
        cur_m = new_masks[k] > 0
        # Backing envelope below k: union of masks[1:k] for k>=2 preserves die-cut outer halo rim while allowing
        # upper foreground layers to widen necks into solid interior backers beneath shared occluded contours.
        if k >= 2:
            below_env = np.zeros((H, W), dtype=bool)
            for mj in orig_masks[1:k]:
                below_env |= mj
            support_env = (below_env | cur_m | occ_k) & base_sheet
        else:
            support_env = (prev_m | cur_m | occ_k) & base_sheet

        # Disallow stamping a bright layer (L* >= 70) visibly across a dark unoccluded host region where
        # layer k had no nearby original visible pixels (prevents alien bright shards across dark eaves/sky).
        ap_zone_k = _ap_zone_for_layer(k)
        ap_open_k = (ap_zone_k & (~orig_masks[k])) if ap_zone_k is not None else None
        if ap_open_k is not None and ap_open_k.any():
            support_env = support_env & (~ap_open_k)
        eff_prot_zone_k = (protect_zone | ap_open_k) if (ap_open_k is not None and ap_open_k.any()) else protect_zone
        vis_env_k = support_env & (~eff_prot_zone_k)
        if layer_Ls[k] >= 70.0:
            under_L = np.full((H, W), layer_Ls[0], dtype=np.float32)
            for j in range(1, k):
                under_L[orig_masks[j]] = layer_Ls[j]
            orig_vis_k = orig_masks[k] & (~occ_k)
            near_orig_vis = (
                (cv2.dilate(orig_vis_k.astype(np.uint8), k_near_vis) > 0)
                if orig_vis_k.any()
                else np.zeros((H, W), dtype=bool)
            )
            dark_unocc_host = (under_L < 60.0) & (~occ_k) & (~near_orig_vis)
            vis_env_k = vis_env_k & (~dark_unocc_host)

        prev_host_k = prev_m if is_stacked_prev[k] else None
        is_frame_anchored_k = _is_frame_anchored_mask(orig_masks[k]) and (not is_led_palette)
        keep_prot_k = eff_prot_zone_k | hero_zone | mono_occ_k
        # Dissolve un-cuttable <1.2 mm internal window cross-mullions between tiny luminous sub-panes BEFORE window protection
        # so multi-pane cabin/building windows become crisp single rectangles instead of cat-paw / hourglass blobs!
        if not is_led_palette:
            m_u8_merged = _dissolve_uncuttable_window_mullions(m_u8, orig_masks, layer_labs, k, keep_prot_k)
            if np.any(m_u8_merged ^ m_u8):
                m_u8 = m_u8_merged
                orig_masks[k] = m_u8 > 0
        win_prot_k, win_rim_k = _detect_protected_window_cutouts(orig_masks, layer_labs, k)
        if ap_open_k is not None and ap_open_k.any():
            win_prot_k = win_prot_k | ap_open_k
        cell_union_k, cell_recs_k = _detect_diecut_protected_cells(orig_masks, k, min_area_mm2=2.2, min_width_mm=1.15)
        if cell_union_k.any():
            win_prot_k = win_prot_k | cell_union_k
            win_rim_k = win_rim_k | ((cv2.dilate(cell_union_k.astype(np.uint8), k_win_rim) > 0) & orig_masks[k])
        tendril_prot_k = mono_occ_k | win_rim_k
        # On framed scenery/water/ground layers, seal tiny (<6.0 mm^2 or <1.8 mm wide) non-glow noise pinholes
        # and prune pre-welded downward-hanging non-hero stalactite tabs (<70 mm^2) into open clearings!
        if is_frame_anchored_k:
            m_u8 = _seal_nonglow_noise_pinholes(
                m_u8, orig_masks, layer_labs, k, vis_env_k, win_prot_k, keep_prot_k
            )
            m_u8 = _prune_downward_hanging_tabs(m_u8, occ_k, keep_prot_k, max_frag_mm2=70.0)
        # First prune fragile sub-0.95mm dangling AA halo ribbons & <8mm^2 micro-beads BEFORE bridge reinforcement
        # (eliminates alien color rim halos around stars/flames AND eliminates 0.5mm dangling-tendril peel fractures!)
        m_u8 = _prune_dangling_tendrils(m_u8, extra_protect=tendril_prot_k)
        reinf_before = reinforced_count
        m_u8 = _reinforce_bridges(
            m_u8, occ_k, support_env, max_iters=6, allow_vis_env=vis_env_k, prev_host_env=prev_host_k,
            win_protect=win_prot_k, is_frame_anchored=is_frame_anchored_k,
            extra_protect=(mono_occ_k if is_frame_anchored_k else tendril_prot_k),
        )
        if cell_recs_k:
            br_added = (m_u8 > 0) & (~orig_masks[k])
            br_clamped = _clamp_addition_for_cells(orig_masks[k].astype(np.uint8), br_added, cell_recs_k)
            if np.any(br_added ^ br_clamped):
                m_u8 = (orig_masks[k] | br_clamped).astype(np.uint8)
        m_u8 = _heal_void_webs_and_slits(
            m_u8, occ_k, support_env, allow_vis_env=vis_env_k, prev_host_env=prev_host_k,
            mono_prot=mono_occ_k, win_protect=win_prot_k, cell_records=cell_recs_k,
        )
        # Strip only true protruding hair-fuzz whiskers (>1.5 px deep from opened core),
        # preserving 1-px smooth contour pixels & crisp convex pine/botanical tips (>=1.2mm backed)!
        m_fuzz = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_fuzz)
        fuzz_diff = (m_u8 > 0) & (m_fuzz == 0)
        m_clean = m_u8.copy()
        stripped_fuzz = False
        fuzz_prot = eff_prot_zone_k | tendril_prot_k
        if fuzz_diff.any() and m_fuzz.any():
            dist_mf = cv2.distanceTransform((m_fuzz == 0).astype(np.uint8), cv2.DIST_L2, 5)
            dist_core = cv2.distanceTransform(np.pad(m_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            solid_core_near = cv2.dilate((dist_core >= (0.60 * float(ppm))).astype(np.uint8), k_check) > 0
            n_fd, cc_fd = cv2.connectedComponents(fuzz_diff.astype(np.uint8), connectivity=8)
            for fl in range(1, n_fd):
                fm = cc_fd == fl
                if (fm & fuzz_prot).any():
                    continue
                max_d_mf = float(dist_mf[fm].max())
                if max_d_mf > 1.5:
                    # Preserve crisp solid convex outer apices (e.g. 36-55 deg pine/leaf tips sitting directly on a >=1.2mm body)
                    touch_core = (cv2.dilate(fm.astype(np.uint8), k_3x3) > 0) & (m_fuzz > 0)
                    if max_d_mf <= max(2.2, 0.90 * float(ppm)) and int(touch_core.sum()) >= 3 and bool((touch_core & solid_core_near).any()):
                        continue
                    m_clean[fm] = 0
                    stripped_fuzz = True
        if stripped_fuzz or reinforced_count > reinf_before:
            m_clean = _prune_dangling_tendrils(m_clean, extra_protect=tendril_prot_k)
        if (
            _probe_open_or_pinch(m_clean, "vis")[1] > 2
            or _probe_open_or_pinch(m_clean, "hidden")[1] > 2
            or _probe_open_or_pinch(m_clean, "audit_1mm")[1] > 2
        ):
            m_clean = _reinforce_bridges(
                m_clean, occ_k, support_env, max_iters=3, allow_vis_env=vis_env_k, prev_host_env=prev_host_k,
                win_protect=win_prot_k, is_frame_anchored=is_frame_anchored_k,
                extra_protect=(mono_occ_k if is_frame_anchored_k else tendril_prot_k),
            )
            if cell_recs_k:
                br2_added = (m_clean > 0) & (~orig_masks[k])
                br2_clamped = _clamp_addition_for_cells(orig_masks[k].astype(np.uint8), br2_added, cell_recs_k)
                if np.any(br2_added ^ br2_clamped):
                    m_clean = ((m_clean > 0) & (orig_masks[k] | br2_clamped)).astype(np.uint8)
        m_clean = _heal_void_webs_and_slits(
            m_clean, occ_k, support_env, allow_vis_env=vis_env_k, prev_host_env=prev_host_k,
            mono_prot=mono_occ_k, win_protect=win_prot_k, cell_records=cell_recs_k,
        )
        if is_frame_anchored_k:
            m_clean = _seal_nonglow_noise_pinholes(
                m_clean, orig_masks, layer_labs, k, vis_env_k, win_prot_k, keep_prot_k
            )

        cand_k = _keep_largest_cc(m_clean > 0)
        if mono_occ_k.any() and not bool(np.all(cand_k[mono_occ_k])):
            cand_k = _keep_largest_cc((m_clean > 0) | mono_occ_k)
        # Per-hero IoU >= 0.85 rollback guard on structural layers: if morphological hardening eroded a hero
        # silhouette below 0.85 IoU, restore the hero region and apply minimal local bridge reinforcement only!
        if hero_boxes_norm:
            for x1, y1, x2, y2 in hero_boxes_norm:
                b_roi = orig_masks[k][y1:y2, x1:x2]
                if int(b_roi.sum()) < 25:
                    continue
                a_roi = cand_k[y1:y2, x1:x2]
                iou_s = float((b_roi & a_roi).sum()) / float(max(int((b_roi | a_roi).sum()), 1))
                if iou_s < 0.85:
                    rb_sub = _thicken_local_hero_pinches(
                        b_roi,
                        base_sheet[y1:y2, x1:x2],
                        target_neck_mm=(float(GLITTER_MIN_PEEL_NECK_MM) if k in glitter_new_set else (float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) if eff_style == "contour_relief" else 1.26)),
                    )
                    cand_rb = cand_k.copy()
                    cand_rb[y1:y2, x1:x2] = rb_sub
                    cand_rb = _keep_largest_cc(cand_rb)
                    if cand_rb.any():
                        cand_k = cand_rb
                        hero_iou_rollbacks += 1
        # Preserve stacked backing invariant (0 Z-cliff overhang / foam_over_air_px==0, 0 visible bleed):
        # any NEW bridge pixels added outside new_masks[k-1] propagate downward into contiguous stacked layers j<k.
        eff_prev = prev_m
        prop_updates = {}
        if is_stacked_prev[k]:
            new_overhang = (cand_k & (~orig_masks[k])) & (~prev_m)
            if new_overhang.any():
                prop_ok = True
                for j in range(k - 1, 0, -1):
                    cur_j = new_masks[j] > 0
                    if not (new_overhang & (~cur_j)).any():
                        break
                    cand_j = (cur_j | new_overhang) & base_sheet
                    n_orig_j = int(cv2.connectedComponents(cur_j.astype(np.uint8), connectivity=8)[0] - 1)
                    if n_orig_j == 1:
                        n_cand_j = int(cv2.connectedComponents(cand_j.astype(np.uint8), connectivity=8)[0] - 1)
                        if n_cand_j != 1:
                            prop_ok = False
                            break
                    prop_updates[j] = cand_j
                    if not is_stacked_prev[j]:
                        break
                if prop_ok:
                    eff_prev = prop_updates.get(k - 1, prev_m)
                else:
                    prop_updates = {}
                    # On framed shadowboxes, a hero sheet resting partially on an inset hero layer k-1 and
                    # solidly backed by lower sheets below_env (e.g. hull over inset sails + water) can keep
                    # localized peel-neck heals backed by below_env without mutating k-1 or creating air overhangs.
                    is_framed_base = bool(
                        base_sheet[0, 0] and base_sheet[0, -1] and base_sheet[-1, 0] and base_sheet[-1, -1]
                    )
                    backed_deeper = (
                        is_framed_base
                        and k >= 2
                        and bool((orig_masks[k] & (~orig_masks[k - 1])).any())
                        and bool(np.all(below_env[new_overhang]))
                    )
                    if not backed_deeper:
                        clipped = cand_k & (prev_m | orig_masks[k])
                        if mono_occ_k.any():
                            clipped |= mono_occ_k
                        if clipped.any():
                            cand_k = _keep_largest_cc(clipped)
        # Prevent bridge reinforcement from collapsing layer k into a bit-identical duplicate of k-1
        if np.any(cand_k ^ eff_prev):
            new_masks[k] = cand_k
            for j, cand_j in prop_updates.items():
                new_masks[j] = cand_j

    # Phase C: Strict Post-Hardening Bottom-Up FLAT_GLUE Host Clamping
    # Guarantee every non-base, non-banner, non-frame FLAT_GLUE layer sits 100% on its coplanar solid host mask
    # (0 overhang pixels over air or lower Z-cliffs, with <1.0mm pinched rim slivers cleaned strictly inside host).
    if new_top_cutoff > 1:
        _copl_tol = 0.12
        _min_plat_px = max(4, int(round(1.0 * float(ppm) * float(ppm))))
        _sup_map = {}
        if isinstance(meta_src, (list, tuple)):
            for _ok, _md in enumerate(meta_src):
                if _ok not in old_to_new or not isinstance(_md, dict):
                    continue
                _ov = _md.get("support_layer_idx")
                if _ov is None:
                    _ov = _md.get("parent_z_idx")
                if _ov is not None and not isinstance(_ov, bool):
                    try:
                        _ovi = int(_ov)
                        if _ovi in old_to_new and old_to_new[_ovi] < old_to_new[_ok]:
                            _sup_map[old_to_new[_ok]] = old_to_new[_ovi]
                    except (TypeError, ValueError):
                        pass
        if isinstance(support_layer_indices, dict):
            for _ok, _ov in support_layer_indices.items():
                if int(_ok) in old_to_new and _ov is not None and int(_ov) in old_to_new:
                    _sup_map[old_to_new[int(_ok)]] = old_to_new[int(_ov)]
        elif isinstance(support_layer_indices, (list, tuple)):
            for _ok, _ov in enumerate(support_layer_indices):
                if _ok in old_to_new and _ov is not None and int(_ov) in old_to_new:
                    _sup_map[old_to_new[_ok]] = old_to_new[int(_ov)]

        def _largest_coplanar_sim(cand_m, z_arr):
            if not cand_m.any():
                return np.zeros((H, W), dtype=bool), 0.0
            z_bins = np.unique(np.round(z_arr[cand_m] * 20.0).astype(np.int32)) / 20.0
            best_m = cand_m
            best_z = float(np.median(z_arr[cand_m]))
            best_n = -1
            for zp in z_bins:
                pm = cand_m & (np.abs(z_arr - float(zp)) <= _copl_tol)
                cnt = int(pm.sum())
                if cnt > best_n:
                    best_n = cnt
                    best_m = pm
                    best_z = float(np.median(z_arr[pm]))
            return best_m, best_z

        def _highest_coplanar_sim(cand_m, z_arr):
            if not cand_m.any():
                return np.zeros((H, W), dtype=bool), 0.0
            z_bins = np.unique(np.round(z_arr[cand_m] * 20.0).astype(np.int32))
            for zb in z_bins[::-1]:
                zv = float(zb) / 20.0
                pm = cand_m & (np.abs(z_arr - zv) <= _copl_tol)
                if int(pm.sum()) >= _min_plat_px:
                    return pm, float(np.median(z_arr[pm]))
            return _largest_coplanar_sim(cand_m, z_arr)

        def _clean_clamped_flat_glue_rim(clamped_b, host_m, k_idx):
            """Remove <1.0 mm pinched rim slivers after host clamping while keeping layer strictly inside host_m."""
            c_u8 = _keep_largest_cc(clamped_b & host_m).astype(np.uint8)
            if not c_u8.any():
                return c_u8 > 0
            c_u8 = _prune_dangling_tendrils(c_u8)
            empty_occ = np.zeros((H, W), dtype=bool)
            vis_host = host_m & (~protect_zone)
            if _probe_open_or_pinch(c_u8, "audit_1mm")[1] > 2:
                c_u8 = _reinforce_bridges(
                    c_u8, empty_occ, host_m, max_iters=3, allow_vis_env=vis_host,
                )
                c_u8 = ((c_u8 > 0) & host_m).astype(np.uint8)
                if _probe_open_or_pinch(c_u8, "audit_1mm")[1] > 2:
                    dist_c = cv2.distanceTransform(
                        np.pad(c_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                    )[1:-1, 1:-1]
                    r_trim = 0.50 * min(float(min_neck_mm), 1.04) * float(ppm)
                    er_c = (dist_c >= max(1.5, r_trim)).astype(np.uint8)
                    if er_c.any():
                        d_back = cv2.distanceTransform((er_c == 0).astype(np.uint8), cv2.DIST_L2, 5)
                        op_c = ((d_back <= r_trim) & (c_u8 > 0)).astype(np.uint8)
                        keep_c = _keep_largest_cc(op_c > 0)
                        if keep_c.any() and int(keep_c.sum()) >= int(0.85 * int(c_u8.sum())):
                            c_u8 = keep_c.astype(np.uint8)
            _, cell_recs_c = _detect_diecut_protected_cells(orig_masks, k_idx, min_area_mm2=2.2, min_width_mm=1.15)
            c_u8 = _heal_void_webs_and_slits(
                c_u8, empty_occ, host_m, allow_vis_env=vis_host, cell_records=cell_recs_c,
            )
            return _keep_largest_cc((c_u8 > 0) & host_m)

        m0_sim = new_masks[0] > 0
        below_u = m0_sim.copy()
        solid_s = m0_sim.copy()
        z_surf = np.where(m0_sim, 0.25, 0.0).astype(np.float32)
        z_ceil = z_surf.copy()
        top_id = np.where(m0_sim, 0, -1).astype(np.int32)
        ceil_id = np.where(m0_sim, 0, -1).astype(np.int32)

        for k in range(1, new_top_cutoff):
            cur_layer_min_neck_mm = (
                max(float(min_neck_mm), float(GLITTER_MIN_PEEL_NECK_MM))
                if (k in glitter_new_set)
                else (
                    min(float(min_neck_mm), float(CONTOUR_MATTE_MIN_PEEL_NECK_MM))
                    if eff_style == "contour_relief"
                    else min(float(min_neck_mm), 1.0)
                )
            )
            if k in drop_empty_mp:
                continue
            mk = new_masks[k] > 0
            if not mk.any():
                continue
            bond_k = str(new_bondings[k]).upper()
            n_cc_k = int(cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)[0] - 1)
            exp_h = _sup_map.get(k)
            if exp_h is not None and not (0 <= exp_h < k):
                exp_h = None

            if bond_k != "FLAT_GLUE":
                prev_m_k = new_masks[k - 1] > 0
                ov_prev = mk & prev_m_k & solid_s
                ov_cum = mk & solid_s
                prev_is_mp = (k - 1) in mp_new_set
                prev_is_centered = not _is_frame_anchored_mask(prev_m_k)
                use_cum = prev_is_mp or prev_is_centered or (
                    int(ov_prev.sum()) < int(0.20 * max(1, int(mk.sum()))) and int(ov_cum.sum()) > int(ov_prev.sum())
                )
                cand_ov = ov_cum if use_cum else ov_prev
                ov_l, sup_z = _largest_coplanar_sim(cand_ov, z_surf)
                if (not _is_frame_anchored_mask(mk)) and cand_ov.any():
                    z_pk_m, z_pk = _highest_coplanar_sim(mk & below_u, z_ceil)
                    if z_pk_m.any() and (z_pk - sup_z) > _copl_tol:
                        ov_h, sup_zh = _highest_coplanar_sim(cand_ov, z_surf)
                        if ov_h.any():
                            ov_l, sup_z = ov_h, sup_zh
                layer_z = sup_z + 1.05
                sup_k = mk & ov_l
                hov_k = mk & (~sup_k)
                z_surf[sup_k] = np.maximum(z_surf[sup_k], layer_z)
                z_ceil[mk] = np.maximum(z_ceil[mk], layer_z)
                top_id[sup_k] = k
                ceil_id[mk] = k
                solid_s |= sup_k
                if hov_k.any():
                    solid_s[hov_k] = False
                below_u |= mk
                continue

            # Multi-piece FLAT_GLUE appliqué (including single-CC surviving sheets in mp_new_set):
            # clamp each piece independently to solid below_u / coplanar solid plateau with 0.55 mm co-tier bridging
            # so a large hero like the cardinal NEVER gets clipped down to a tiny overlapping branch sliver!
            if k in mp_new_set and n_cc_k >= 1:
                is_text_c = k in text_new_set
                host_mp = (new_masks[exp_h] > 0) & below_u if exp_h is not None else below_u
                n_c, lab_c, st_c, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
                clean_mp_c = np.zeros((H, W), dtype=bool)
                mp_changed = False
                for cid in range(1, n_c):
                    cm_b = lab_c == cid
                    cm = cm_b.astype(np.uint8)
                    in_hc = bool(hero_zone.any() and (cm_b & hero_zone).any())
                    sol_cm = _comp_solidity(cm)
                    is_spoked_sf = bool(0.18 <= sol_cm <= 0.65 and float(st_c[cid, cv2.CC_STAT_AREA]) / max(float(ppm) * float(ppm), 1e-6) >= 5.0)
                    # Select per-piece host: honor exp_h when it covers >=85% (amodal parent) or >=90% of this piece; otherwise allow any solid lower plateau (e.g. L01 sky sheet)!
                    exp_h_req = 0.85 if (exp_h is not None and exp_h in amodal_new_set) else 0.90
                    if exp_h is not None and int((cm_b & host_mp).sum()) >= int(round(exp_h_req * float(cm_b.sum()))):
                        piece_host = host_mp
                    else:
                        c_b = cm_b & below_u
                        if not c_b.any():
                            mp_changed = True
                            continue
                        piece_host, base_tier_z = _largest_coplanar_sim(c_b, z_ceil)
                        if piece_host.any():
                            # Allow multi-piece FLAT_GLUE appliqué (e.g. tall candles) to bridge thin 0.25-0.50mm
                            # co-tier FLAT_GLUE cardstock seams without ever crossing a >=0.80mm FOAM_TAPE step cliff.
                            same_tier = c_b & (np.abs(z_ceil - float(base_tier_z)) <= 0.55)
                            if int(same_tier.sum()) > int(piece_host.sum()):
                                piece_host = below_u & (np.abs(z_ceil - float(base_tier_z)) <= 0.55)
                        if not piece_host.any():
                            piece_host = below_u
                    cm_clamped = (cm_b & piece_host).astype(np.uint8)
                    if np.any(cm_clamped ^ cm):
                        mp_changed = True
                    if not cm_clamped.any():
                        continue
                    min_a_cl = 1.40 if is_text_c else (4.0 if (in_hc or is_spoked_sf) else 6.0)
                    min_w_cl = 1.20 if is_text_c else (1.05 if is_spoked_sf else (1.35 if in_hc else 1.9))
                    if float(cm_clamped.sum()) / max(float(ppm) * float(ppm), 1e-6) < min_a_cl:
                        mp_changed = True
                        continue
                    if is_text_c or in_hc or is_spoked_sf or not _has_fragile_pinch_lt_mm(cm_clamped, max(1.26, float(cur_layer_min_neck_mm))):
                        keep_p = cm_clamped > 0
                    else:
                        op_c = cv2.morphologyEx(cm_clamped, cv2.MORPH_OPEN, k_check)
                        keep_p = (cm_clamped > 0) if (op_c.any() and _probe_open_or_pinch(cm_clamped, "audit_1mm")[1] <= 2) else (op_c > 0)
                    if keep_p.any():
                        n_kp, lab_kp, st_kp, _ = cv2.connectedComponentsWithStats((keep_p & piece_host).astype(np.uint8), connectivity=8)
                        added_kp = False
                        p2_cl = max(float(ppm) * float(ppm), 1e-6)
                        pinch_thr_c = max(1.26, float(cur_layer_min_neck_mm))
                        for kpi in range(1, n_kp):
                            a_kp = float(st_kp[kpi, cv2.CC_STAT_AREA]) / p2_cl
                            if a_kp < min_a_cl:
                                continue
                            sub_kp = (lab_kp == kpi).astype(np.uint8)
                            # Heal any < 1.26 mm pinch introduced by Phase C host clipping (e.g. L01/L02 edge slicing a snowflake arm)
                            if _has_fragile_pinch_lt_mm(sub_kp, pinch_thr_c):
                                excl_c_kp = (cv2.dilate(clean_mp_c.astype(np.uint8), k_3x3) > 0) if clean_mp_c.any() else None
                                env_kp = piece_host & (~excl_c_kp if excl_c_kp is not None else piece_host)
                                if is_spoked_sf:
                                    sub_kp = _thicken_spoked_arms_safely(
                                        sub_kp > 0, env_kp, target_min_w_mm=max(1.48, float(cur_layer_min_neck_mm) + 0.08), max_iters=3
                                    ).astype(np.uint8)
                                if _has_fragile_pinch_lt_mm(sub_kp, pinch_thr_c):
                                    sub_kp = _thicken_local_hero_pinches(sub_kp > 0, env_kp, max_iters=4, target_neck_mm=pinch_thr_c).astype(np.uint8)
                                if _probe_open_or_pinch(sub_kp, "audit_1mm", target_neck_mm=1.06)[1] > 2:
                                    # Keep largest safe >= 1.18 mm sub-lobe after host clipping rather than emitting a peel fracture
                                    er_s = cv2.erode(sub_kp, k_vis_disk, anchor=(k_vis_d // 2, k_vis_d // 2), borderType=cv2.BORDER_CONSTANT, borderValue=0)
                                    if er_s.any():
                                        sub_kp = (_keep_largest_cc(
                                            (cv2.dilate(er_s, k_vis_disk, anchor=((k_vis_d - 1) // 2, (k_vis_d - 1) // 2), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
                                            & (sub_kp > 0)
                                        )).astype(np.uint8)
                                a_kp = float(sub_kp.sum()) / p2_cl
                                if a_kp < min_a_cl:
                                    continue
                            w_kp = 2.0 * float(cv2.distanceTransform(sub_kp, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                            if w_kp >= min_w_cl:
                                clean_mp_c |= (sub_kp > 0)
                                added_kp = True
                        if not added_kp or n_kp > 2:
                            mp_changed = True
                    else:
                        mp_changed = True
                if mp_changed and clean_mp_c.any():
                    mk = clean_mp_c
                    new_masks[k] = mk
                n_c2, lab_c2, st_c2, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
                for cid in range(1, n_c2):
                    cx0 = int(st_c2[cid, cv2.CC_STAT_LEFT])
                    cy0 = int(st_c2[cid, cv2.CC_STAT_TOP])
                    cw0 = int(st_c2[cid, cv2.CC_STAT_WIDTH])
                    ch0 = int(st_c2[cid, cv2.CC_STAT_HEIGHT])
                    ys_s, xs_s = slice(cy0, cy0 + ch0), slice(cx0, cx0 + cw0)
                    comp_s = lab_c2[ys_s, xs_s] == cid
                    c_cont = comp_s & below_u[ys_s, xs_s]
                    if not c_cont.any():
                        solid_s[ys_s, xs_s][comp_s] = False
                        continue
                    c_plat, c_bz = _largest_coplanar_sim(c_cont, z_ceil[ys_s, xs_s])
                    c_tier = c_cont & (np.abs(z_ceil[ys_s, xs_s] - float(c_bz)) <= 0.55)
                    if int(c_tier.sum()) > int(c_plat.sum()):
                        c_plat = c_tier
                    c_ps = c_plat & solid_s[ys_s, xs_s]
                    if c_ps.any():
                        z_surf[ys_s, xs_s][c_ps] = np.maximum(z_surf[ys_s, xs_s][c_ps], z_ceil[ys_s, xs_s][c_ps] + 0.25)
                        top_id[ys_s, xs_s][c_ps] = k
                    z_ceil[ys_s, xs_s][comp_s] = np.maximum(z_ceil[ys_s, xs_s][comp_s], z_ceil[ys_s, xs_s][comp_s] + 0.25)
                    ceil_id[ys_s, xs_s][comp_s] = k
                    hov_c = comp_s & (~c_ps)
                    if hov_c.any():
                        solid_s[ys_s, xs_s][hov_c] = False
                below_u |= mk
                continue

            # Single-piece rigid FLAT_GLUE layer (including cumulative die-cut layers and 1-piece FLAT_GLUE sheets):
            # strictly clamp any overhanging pixels to the coplanar solid host mask!
            # For pre-validated stencil text plaques (k in text_new_set) mounted atop an immediate rigid non-FLAT_GLUE
            # backing plaque (new_masks[k - 1], e.g. L05 backing plaque bridging an air cutout in L01), clamp strictly
            # to that rigid backing plaque rather than carving through the plaque's letter/border rim!
            if (k in text_new_set) and k >= 1 and str(new_bondings[k - 1]).upper() != "FLAT_GLUE":
                rigid_back = new_masks[k - 1] > 0
                if (mk & rigid_back).any():
                    if (mk & (~rigid_back)).any():
                        clamped_t = _clean_clamped_flat_glue_rim(mk, rigid_back, k)
                        if clamped_t.any():
                            mk = clamped_t
                            new_masks[k] = mk
                    z_back_t = float(np.median(z_ceil[mk & rigid_back])) if (mk & rigid_back).any() else float(k - 1)
                    z_surf[mk] = np.maximum(z_surf[mk], z_back_t + 0.25)
                    z_ceil[mk] = np.maximum(z_ceil[mk], z_back_t + 0.25)
                    top_id[mk] = k
                    ceil_id[mk] = k
                    below_u |= mk
                    continue
            contact_k = mk & solid_s
            if exp_h is not None and int((contact_k & (new_masks[exp_h] > 0)).sum()) >= int(round(0.85 * max(1, int(contact_k.sum())))):
                plat_k, base_z_k = _highest_coplanar_sim(contact_k & (new_masks[exp_h] > 0), z_surf)
            else:
                plat_k, base_z_k = _highest_coplanar_sim(contact_k, z_surf)
                plat_lg, base_z_lg = _largest_coplanar_sim(contact_k, z_surf)
                if plat_lg.any() and int(plat_lg.sum()) >= int(round(0.65 * max(1, int(contact_k.sum())))) and int(plat_k.sum()) < int(round(0.25 * max(1, int(contact_k.sum())))):
                    plat_k, base_z_k = plat_lg, base_z_lg

            if plat_k.any():
                coplanar_host = solid_s & (np.abs(z_surf - base_z_k) <= _copl_tol) & (z_ceil <= base_z_k + _copl_tol)
                if exp_h is not None and int((plat_k & (new_masks[exp_h] > 0)).sum()) >= int(round(0.85 * max(1, int(plat_k.sum())))):
                    coplanar_host &= (new_masks[exp_h] > 0)
                else:
                    vals_h = top_id[plat_k]
                    vals_h = vals_h[vals_h >= 0]
                    dom_h = int(np.bincount(vals_h).argmax()) if vals_h.size > 0 else (k - 1)
                    if dom_h == k - 1 and int((plat_k & (new_masks[k - 1] > 0)).sum()) >= int(0.85 * max(1, int(plat_k.sum()))):
                        coplanar_host &= (new_masks[k - 1] > 0)

                if (mk & (~coplanar_host)).any():
                    clamped_k = _clean_clamped_flat_glue_rim(mk, coplanar_host, k)
                    if clamped_k.any():
                        mk = clamped_k
                        new_masks[k] = mk
                plat_final = mk & coplanar_host
                z_surf[plat_final] = np.maximum(z_surf[plat_final], base_z_k + 0.25)
                z_ceil[mk] = np.maximum(z_ceil[mk], base_z_k + 0.25)
                top_id[plat_final] = k
                ceil_id[mk] = k
                hov_f = mk & (~plat_final)
                if hov_f.any():
                    solid_s[hov_f] = False
            else:
                solid_s[mk] = False
            below_u |= mk

    # Post-Hardening Peel-Neck Verification Loop:
    # Guarantee zero kept piece in mp_new_set or non-exempt structural layers fractures under 1.06 mm erosion
    # (1.35 mm for glitter layers) after 5-ppm quantization & prior to 16-ppm SVG cubic refit!
    if new_top_cutoff > 1:
        p2_ver = max(float(ppm) * float(ppm), 1e-6)
        min_ver_lobe_px = max(2, int(round(0.18 * p2_ver)))
        below_ver = (new_masks[0] > 0).copy()
        inter_below_ver = np.zeros((H, W), dtype=bool)
        for k in range(1, new_top_cutoff):
            if k in drop_empty_mp or k in text_new_set:
                if k < len(new_masks):
                    mk_skip_v = new_masks[k] > 0
                    below_ver |= mk_skip_v
                    inter_below_ver |= mk_skip_v
                continue
            mk_v = new_masks[k] > 0
            if not mk_v.any():
                continue
            is_glitter_k = k in glitter_new_set
            min_erosion_mm = (
                max(float(GLITTER_MIN_PEEL_NECK_MM) + 0.14, float(min_neck_mm))
                if is_glitter_k
                else (max(float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) + 0.14, float(min_neck_mm)) if eff_style == "contour_relief" else 1.08)
            )
            cur_layer_min_neck_mm = min_erosion_mm
            r_ver = 0.50 * min_erosion_mm * max(float(ppm), 1e-6)
            er_ver_thr = max(1.5, r_ver + 0.5)

            def _fractures_at_ver(comp_u8):
                dt_v = cv2.distanceTransform(
                    np.pad(comp_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                er_v = (dt_v >= er_ver_thr).astype(np.uint8)
                n_ev, _, st_ev, _ = cv2.connectedComponentsWithStats(er_v, connectivity=8)
                sig_ev = sum(1 for lb in range(1, n_ev) if int(st_ev[lb, cv2.CC_STAT_AREA]) >= min_ver_lobe_px)
                if sig_ev > 1:
                    return True
                if eff_style == "contour_relief":
                    if n_ev > 2 or sig_ev == 0:
                        return True
                    ring_t_v, *_ = _find_bg_void_merges(comp_u8, er_v, ppm, pad=2)
                    if ring_t_v > 0:
                        return True
                    er_f_thr = max(1.0, 0.75 * r_ver + 0.5)
                    er_fv = (dt_v >= er_f_thr).astype(np.uint8)
                    n_efv, _, st_efv, _ = cv2.connectedComponentsWithStats(er_fv, connectivity=8)
                    if sum(1 for lb in range(1, n_efv) if int(st_efv[lb, cv2.CC_STAT_AREA]) >= min_ver_lobe_px) > 1:
                        return True
                if _probe_open_or_pinch(comp_u8, "audit_1mm", target_neck_mm=min_erosion_mm)[1] > 2:
                    return True
                return False

            if k in mp_new_set:
                n_vm, lab_vm, st_vm, _ = cv2.connectedComponentsWithStats(mk_v.astype(np.uint8), connectivity=8)
                verified_mp = np.zeros((H, W), dtype=bool)
                mp_ver_changed = False
                for cid in range(1, n_vm):
                    cm_u = (lab_vm == cid).astype(np.uint8)
                    # Fill tiny < 1.80 mm^2 enclosed interior pinholes inside non-text mp pieces so VM_CONFETTI_SEVERE
                    # (< 1.00 mm^2) and < 0.35 mm tight drag loops on pinhole specks never leak into compiled SVGs.
                    inv_cu = (cm_u == 0).astype(np.uint8)
                    nh_cu, lab_hcu, st_hcu, _ = cv2.connectedComponentsWithStats(inv_cu, connectivity=4)
                    if nh_cu > 2:
                        min_hole_ver_px = 1.80 * p2_ver
                        for hi_cu in range(1, nh_cu):
                            hx0 = int(st_hcu[hi_cu, cv2.CC_STAT_LEFT])
                            hy0 = int(st_hcu[hi_cu, cv2.CC_STAT_TOP])
                            hw0 = int(st_hcu[hi_cu, cv2.CC_STAT_WIDTH])
                            hh0 = int(st_hcu[hi_cu, cv2.CC_STAT_HEIGHT])
                            if hx0 == 0 or hy0 == 0 or (hx0 + hw0) >= W or (hy0 + hh0) >= H:
                                continue
                            if float(st_hcu[hi_cu, cv2.CC_STAT_AREA]) < min_hole_ver_px:
                                cm_u[lab_hcu == hi_cu] = 1
                                mp_ver_changed = True
                    area_cm = float(int(cm_u.sum())) / p2_ver
                    w_cm = 2.0 * float(cv2.distanceTransform(cm_u, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                    in_hero_v = bool(hero_zone.any() and ((cm_u > 0) & hero_zone).any())
                    in_inter_v = bool(
                        k >= 2
                        and inter_below_ver.any()
                        and int(((cm_u > 0) & inter_below_ver).sum()) >= int(round(0.85 * max(1, int((cm_u > 0).sum()))))
                    )
                    other_excl_v = (
                        cv2.dilate((mk_v & (lab_vm != cid) | verified_mp).astype(np.uint8), k_3x3) > 0
                    )
                    if (
                        (in_hero_v or in_inter_v)
                        and 3.0 <= area_cm < 12.0
                        and (area_cm < 6.3 or w_cm < 1.88)
                        and w_cm >= 1.40
                        and _comp_solidity(cm_u) >= 0.65
                    ):
                        safe_env_v = (inter_below_ver if in_inter_v else below_ver) & below_ver & base_sheet & (~protect_zone) & (~other_excl_v)
                        dot_v = cm_u.copy()
                        for _ in range(3):
                            if (float(dot_v.sum()) / p2_ver) >= 6.45 and (2.0 * float(cv2.distanceTransform(dot_v, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)) >= 1.95:
                                break
                            nxt_dv = (cv2.dilate(dot_v, k_3x3) > 0) & safe_env_v
                            if not np.any(nxt_dv ^ (dot_v > 0)):
                                break
                            dot_v = nxt_dv.astype(np.uint8)
                        area_dv = float(dot_v.sum()) / p2_ver
                        w_dv = 2.0 * float(cv2.distanceTransform(dot_v, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                        if area_dv >= 6.3 and w_dv >= 1.88:
                            cm_u = dot_v
                            area_cm = area_dv
                            w_cm = w_dv
                            mp_ver_changed = True
                    if area_cm < 6.3:
                        mp_ver_changed = True
                        continue
                    if not _fractures_at_ver(cm_u) and w_cm >= 1.88:
                        verified_mp |= (cm_u > 0)
                        continue
                    mp_ver_changed = True
                    other_excl = (
                        (cv2.dilate((mk_v & (lab_vm != cid) | verified_mp).astype(np.uint8), k_3x3) > 0)
                    )
                    safe_env = below_ver & base_sheet & (~protect_zone) & (~other_excl)
                    sol_v = _comp_solidity(cm_u)
                    work_u = cm_u.copy()
                    if (sol_v <= 0.65 or w_cm < 1.88) and area_cm <= 250.0 and w_cm <= 6.5:
                        work_u = _thicken_spoked_arms_safely(
                            work_u > 0, safe_env, target_min_w_mm=max(1.52, min_erosion_mm + 0.18), max_iters=3
                        ).astype(np.uint8)
                    if _fractures_at_ver(work_u):
                        work_u = _thicken_local_hero_pinches(
                            work_u > 0, safe_env, max_iters=6, target_neck_mm=max(1.26, min_erosion_mm + 0.12)
                        ).astype(np.uint8)
                    if _fractures_at_ver(work_u) and sol_v <= 0.68 and area_cm <= 150.0:
                        # Radial spoke bridge on thin-armed spoked stars/snowflakes: connect severed arm cores cleanly
                        # to the central hub on cm_u before trimming so all star points survive mat-peel verification!
                        base_sp = cm_u if cm_u.any() else work_u
                        dt_sp = cv2.distanceTransform(
                            np.pad(base_sp, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                        )[1:-1, 1:-1]
                        er_sp_thr = max(1.5, min(er_ver_thr, 0.50 * min_erosion_mm * max(float(ppm), 1e-6)))
                        er_sp = (dt_sp >= er_sp_thr).astype(np.uint8)
                        n_sp, _, st_sp, cent_sp = cv2.connectedComponentsWithStats(er_sp, connectivity=8)
                        if n_sp >= 3:
                            best_sp = 1 + int(np.argmax([int(st_sp[lb, cv2.CC_STAT_AREA]) for lb in range(1, n_sp)]))
                            cx0_s = int(round(float(cent_sp[best_sp][0])))
                            cy0_s = int(round(float(cent_sp[best_sp][1])))
                            thick_sp = max(7, int(math.ceil(2.0 * float(er_ver_thr))))
                            bridged_sp = np.zeros_like(base_sp)
                            for lb in range(1, n_sp):
                                if lb == best_sp:
                                    continue
                                cx_s = int(round(float(cent_sp[lb][0])))
                                cy_s = int(round(float(cent_sp[lb][1])))
                                cv2.line(bridged_sp, (cx_s, cy_s), (cx0_s, cy0_s), 1, thickness=thick_sp)
                            cand_sp = ((base_sp > 0) | ((bridged_sp > 0) & safe_env)).astype(np.uint8)
                            if (
                                not _fractures_at_ver(cand_sp)
                                and _comp_solidity(cand_sp) <= 0.86
                            ):
                                work_u = cand_sp
                    if _fractures_at_ver(work_u):
                        # Last-resort clean trim: open at verify radius & keep largest valid core (>= 6.3 mm^2),
                        # dropping any detached sub-bridge crumb that would shatter during mat peel!
                        dt_w = cv2.distanceTransform(
                            np.pad(work_u, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                        )[1:-1, 1:-1]
                        er_w = (dt_w >= er_ver_thr).astype(np.uint8)
                        if er_w.any():
                            n_ew, cc_ew, st_ew, _ = cv2.connectedComponentsWithStats(er_w, connectivity=8)
                            best_ew = 1 + int(np.argmax([int(st_ew[lb, cv2.CC_STAT_AREA]) for lb in range(1, n_ew)]))
                            d_ew = cv2.distanceTransform((cc_ew != best_ew).astype(np.uint8), cv2.DIST_L2, 5)
                            trimmed = ((d_ew <= (r_ver + 0.5)) & (work_u > 0)).astype(np.uint8)
                            trimmed = _keep_largest_cc(trimmed > 0).astype(np.uint8)
                            if float(trimmed.sum()) / p2_ver >= 6.3 and not _fractures_at_ver(trimmed):
                                work_u = trimmed
                            else:
                                work_u = None
                        else:
                            work_u = None
                    if work_u is not None and work_u.any():
                        w_fin = 2.0 * float(cv2.distanceTransform(work_u, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                        a_fin = float(work_u.sum()) / p2_ver
                        if a_fin >= 6.3 and w_fin >= 1.88:
                            verified_mp |= (work_u > 0)
                if mp_ver_changed:
                    if verified_mp.any():
                        new_masks[k] = verified_mp
                    else:
                        drop_empty_mp.add(k)
            else:
                mk_u = mk_v.astype(np.uint8)
                if _fractures_at_ver(mk_u):
                    occ_v = np.zeros((H, W), dtype=bool)
                    for mj_v in new_masks[k + 1:]:
                        occ_v |= (mj_v > 0)
                    sup_v = (below_ver | mk_v | occ_v) & base_sheet & (~protect_zone)
                    healed_v = _thicken_local_hero_pinches(
                        mk_v, sup_v, max_iters=6, target_neck_mm=max(1.29, min_erosion_mm + 0.12)
                    )
                    if eff_style == "contour_relief" and healed_v.any() and _fractures_at_ver(healed_v.astype(np.uint8)):
                        for _rt_it in range(5):
                            hv_u8 = healed_v.astype(np.uint8)
                            dt_hv = cv2.distanceTransform(
                                np.pad(hv_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                            )[1:-1, 1:-1]
                            er_hv = (dt_hv >= er_ver_thr).astype(np.uint8)
                            ring_tv, r_merges, cb_rv, ca_rv, ext_rv, _ = _find_bg_void_merges(hv_u8, er_hv, ppm, pad=2)
                            if ring_tv <= 0:
                                break
                            r_web = _extract_local_ring_pinch_web(
                                hv_u8, er_hv, r_merges, cb_rv[2:-2, 2:-2], ca_rv[2:-2, 2:-2], r_ver * 2.0, ext_rv
                            )
                            if not r_web.any():
                                break
                            w_dil = (cv2.dilate(r_web.astype(np.uint8), k_3x3) > 0) & sup_v
                            if not w_dil.any():
                                break
                            healed_v = healed_v | w_dil
                        if _fractures_at_ver(healed_v.astype(np.uint8)):
                            hv_u8 = healed_v.astype(np.uint8)
                            dt_hv = cv2.distanceTransform(
                                np.pad(hv_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                            )[1:-1, 1:-1]
                            er_hv = (dt_hv >= er_ver_thr).astype(np.uint8)
                            n_ehv, cc_ehv, st_ehv, _ = cv2.connectedComponentsWithStats(er_hv, connectivity=8)
                            if n_ehv > 2:
                                best_ehv = 1 + int(np.argmax([int(st_ehv[lb, cv2.CC_STAT_AREA]) for lb in range(1, n_ehv)]))
                                min_keep_lobe_px = max(16, int(round(4.0 * p2_ver)))
                                bridge_w = max(3, int(math.ceil((min_erosion_mm + 0.15) * max(float(ppm), 1e-6))))
                                bridged_hv = hv_u8.copy()
                                main_pts_hv = np.argwhere(cc_ehv == best_ehv)
                                for lb in range(1, n_ehv):
                                    if lb == best_ehv or int(st_ehv[lb, cv2.CC_STAT_AREA]) < min_keep_lobe_px:
                                        continue
                                    sub_pts_hv = np.argwhere(cc_ehv == lb)
                                    if len(main_pts_hv) == 0 or len(sub_pts_hv) == 0:
                                        continue
                                    # Subsample up to 250 points for O(1) ms closest-pair bridge lookup
                                    m_s = main_pts_hv[::max(1, len(main_pts_hv) // 250)]
                                    s_s = sub_pts_hv[::max(1, len(sub_pts_hv) // 250)]
                                    d2 = ((m_s[:, None, :] - s_s[None, :, :]) ** 2).sum(axis=2)
                                    mi_b, si_b = np.unravel_index(int(np.argmin(d2)), d2.shape)
                                    p1 = (int(m_s[mi_b, 1]), int(m_s[mi_b, 0]))
                                    p2 = (int(s_s[si_b, 1]), int(s_s[si_b, 0]))
                                    if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) <= 6.0 * max(float(ppm), 1e-6):
                                        cv2.line(bridged_hv, p1, p2, 1, thickness=bridge_w)
                                hv_u8 = (bridged_hv > 0) & base_sheet & (~protect_zone)
                                hv_u8 = (hv_u8 | (mk_v & protect_zone)).astype(np.uint8)
                                dt_hv = cv2.distanceTransform(
                                    np.pad(hv_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                                )[1:-1, 1:-1]
                                er_hv = (dt_hv >= er_ver_thr).astype(np.uint8)
                                n_ehv, cc_ehv, st_ehv, _ = cv2.connectedComponentsWithStats(er_hv, connectivity=8)
                            if er_hv.any():
                                best_ehv = 1 + int(np.argmax([int(st_ehv[lb, cv2.CC_STAT_AREA]) for lb in range(1, n_ehv)]))
                                core_keep = (cc_ehv == best_ehv)
                                # Also retain any secondary lobe that survived with >= 4 mm^2 if it merged cleanly above
                                d_hv = cv2.distanceTransform((~core_keep).astype(np.uint8), cv2.DIST_L2, 5)
                                op_hv = ((d_hv <= (r_ver + 0.55)) & (hv_u8 > 0)) | (mk_v & protect_zone)
                                cand_trim = _keep_largest_cc(op_hv)
                                if cand_trim.any() and float(cand_trim.sum()) >= 0.70 * float(mk_v.sum()):
                                    healed_v = cand_trim
                    if is_stacked_prev[k]:
                        # Keep structural stacking clean (propagate overhang pixels down if stacked, else clamp to below_ver)
                        over_v = healed_v & (~mk_v) & (~(new_masks[k - 1] > 0))
                        if over_v.any() and np.all(base_sheet[over_v]):
                            prop_ok_v = True
                            prop_v = {}
                            for j in range(k - 1, 0, -1):
                                cj = new_masks[j] > 0
                                cand_j = (cj | over_v) & base_sheet
                                if int(cv2.connectedComponents(cj.astype(np.uint8), connectivity=8)[0] - 1) == 1 and int(cv2.connectedComponents(cand_j.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                                    prop_ok_v = False
                                    break
                                prop_v[j] = cand_j
                                if not is_stacked_prev[j]:
                                    break
                            if prop_ok_v:
                                for j, cj in prop_v.items():
                                    new_masks[j] = cj
                            else:
                                healed_v = (healed_v & (new_masks[k - 1] > 0)) | mk_v
                    if healed_v.any() and np.any(healed_v ^ (new_masks[k - 1] > 0)):
                        new_masks[k] = _keep_largest_cc(healed_v)
            if eff_style == "contour_relief" and (k not in mp_new_set) and new_masks[k].any():
                # Potrace splits 8-connected diagonal pixel touches into tiny < 1.0 mm^2 crumbs; keep 1 clean 4-CC!
                mk4_u8 = (new_masks[k] > 0).astype(np.uint8)
                n4_k, cc4_k, st4_k, _ = cv2.connectedComponentsWithStats(mk4_u8, connectivity=4)
                if n4_k > 2:
                    best4_k = 1 + int(np.argmax([int(st4_k[lb, cv2.CC_STAT_AREA]) for lb in range(1, n4_k)]))
                    mk4_clean = (cc4_k == best4_k)
                    if mk4_clean.any() and float(mk4_clean.sum()) >= 0.96 * float(mk4_u8.sum()):
                        new_masks[k] = mk4_clean
            mk_upd_v = new_masks[k] > 0
            below_ver |= mk_upd_v
            inter_below_ver |= mk_upd_v

        # §12.1 Selective local-centroid symmetry healing on geometric ornament layers / high-symmetry sub-motifs
        new_layer_names = [
            str(layer_names[kept_indices[idx_k]]) if (layer_names and idx_k < len(kept_indices) and kept_indices[idx_k] < len(layer_names)) else ""
            for idx_k in range(len(new_masks))
        ]
        below_sym = (new_masks[0] > 0).copy()
        for k_s in range(1, new_top_cutoff):
            if k_s in drop_empty_mp or k_s in text_new_set:
                if k_s < len(new_masks):
                    below_sym |= (new_masks[k_s] > 0)
                continue
            mk_s = new_masks[k_s] > 0
            if not mk_s.any():
                continue
            role_s = new_layer_names[k_s] if k_s < len(new_layer_names) else ""
            role_has_sym_tag = any(tok in re.sub(r"[_-]+", " ", role_s.lower()) for tok in _SYMMETRIC_MOTIF_TOKENS)
            if _is_frame_anchored_mask(mk_s) and (not role_has_sym_tag):
                below_sym |= mk_s
                continue
            pre_s = orig_masks[k_s] if k_s < len(orig_masks) else None
            if is_stacked_prev[k_s] and k_s >= 1:
                sup_sym = (new_masks[k_s - 1] > 0) & base_sheet & (~protect_zone)
            else:
                sup_sym = below_sym & base_sheet & (~protect_zone)
            healed_s, sym_info = heal_local_motif_symmetry(
                mk_s,
                float(ppm),
                support_env=sup_sym,
                allow_glitter=(k_s in glitter_new_set),
                motif_hint=role_s,
                pre_peel_mask=pre_s,
                protect_holes=(k_s not in mp_new_set),
                multi_cc_cluster=(k_s in mp_new_set),
            )
            if int(sym_info.get("healed_components", 0)) > 0 and healed_s.any():
                new_masks[k_s] = healed_s
            below_sym |= (new_masks[k_s] > 0)

    if drop_empty_mp and (len(new_masks) - len(drop_empty_mp)) >= 2:
        keep_idx = [i for i in range(len(new_masks)) if i not in drop_empty_mp]
        remap_mp = {old_i: new_i for new_i, old_i in enumerate(keep_idx)}
        kept_orig_idxs = [kept_orig_idxs[i] for i in keep_idx]
        new_masks = [new_masks[i] for i in keep_idx]
        new_colors = [new_colors[i] for i in keep_idx]
        new_bondings = [new_bondings[i] for i in keep_idx]
        new_top_cutoff = max(1, len(new_masks) - max(0, int(protect_top_layers)))
        mp_new_set = {remap_mp[i] for i in mp_new_set if i in remap_mp}
        remapped_pen = []
        for p in new_pen:
            hi = int(p.get("host_layer_idx", -1))
            if hi in remap_mp:
                p_copy = dict(p)
                p_copy["host_layer_idx"] = remap_mp[hi]
                remapped_pen.append(p_copy)
            else:
                # Re-home to nearest surviving lower layer if available; otherwise drop unbacked pen path
                lower = [old_i for old_i in keep_idx if old_i < hi]
                if lower:
                    p_copy = dict(p)
                    p_copy["host_layer_idx"] = remap_mp[lower[-1]]
                    remapped_pen.append(p_copy)
        new_pen = remapped_pen

    # Deduplicate consecutive identical or sub-5mm^2 near-identical interior masks (which Potrace/RDP collapses into duplicate mats!)
    pen_host_set = {int(p["host_layer_idx"]) for p in new_pen}
    min_xor_px = max(1, int(round(5.0 * float(ppm) * float(ppm))))
    dedup_idx = [0]
    for k in range(1, len(new_masks)):
        prev_i = dedup_idx[-1]
        if (
            k >= new_top_cutoff
            or k in mp_new_set
            or prev_i in mp_new_set
            or k in amodal_new_set
            or prev_i in amodal_new_set
        ):
            dedup_idx.append(k)
            continue
        xor_px = int(np.count_nonzero((new_masks[k] > 0) ^ (new_masks[prev_i] > 0)))
        if xor_px >= min_xor_px:
            dedup_idx.append(k)
        elif prev_i > 0 and prev_i not in pen_host_set and prev_i < new_top_cutoff:
            # Keep upper visible layer k over nearly-identical buried layer prev_i (never delete L00 BASE_SHEET!)
            dedup_idx[-1] = k
        elif k in pen_host_set:
            # Both prev_i and k host distinct pen ink -> retain both rather than dropping ink
            dedup_idx.append(k)
    if len(dedup_idx) < len(new_masks):
        orig_base_bonding = new_bondings[0]
        remap = {}
        last_new = 0
        for old_k in range(len(new_masks)):
            if old_k in dedup_idx:
                last_new = dedup_idx.index(old_k)
            remap[old_k] = last_new
        kept_orig_idxs = [kept_orig_idxs[i] for i in dedup_idx]
        new_masks = [new_masks[i] for i in dedup_idx]
        new_colors = [new_colors[i] for i in dedup_idx]
        new_bondings = [new_bondings[i] for i in dedup_idx]
        new_top_cutoff = max(1, len(new_masks) - max(0, int(protect_top_layers)))
        if dedup_idx[0] != 0:
            new_bondings[0] = orig_base_bonding
        for p in new_pen:
            p["host_layer_idx"] = remap.get(int(p["host_layer_idx"]), 0)
        mp_new_set = {remap[i] for i in mp_new_set if i in remap}
        amodal_new_set = {remap[i] for i in amodal_new_set if i in remap}

    # Final safety pass: drop exact consecutive identical masks (including pairs involving appliqué sheets),
    # exempting active amodal_completed / amodal_base / occluded_subpart assembly layers.
    dup_cutoff = len(new_masks) - max(0, int(protect_top_layers))
    if len(new_masks) > 2:
        changed_dup = True
        while changed_dup and len(new_masks) > 2:
            changed_dup = False
            dup_cutoff = len(new_masks) - max(0, int(protect_top_layers))
            for i in range(1, min(len(new_masks), max(1, dup_cutoff))):
                if new_masks[i].shape == new_masks[i - 1].shape and not np.any((new_masks[i] > 0) ^ (new_masks[i - 1] > 0)):
                    if i in amodal_new_set or (i - 1) in amodal_new_set:
                        continue
                    drop_i = (i - 1) if (i - 1) > 0 else i
                    keep_d = [idx for idx in range(len(new_masks)) if idx != drop_i]
                    orig_base_b = new_bondings[0]
                    remap_d = {}
                    for new_pos, old_pos in enumerate(keep_d):
                        remap_d[old_pos] = new_pos
                    fallback_pos = remap_d.get(drop_i + 1, remap_d.get(drop_i - 1, 0))
                    kept_orig_idxs = [kept_orig_idxs[idx] for idx in keep_d]
                    new_masks = [new_masks[idx] for idx in keep_d]
                    new_colors = [new_colors[idx] for idx in keep_d]
                    new_bondings = [new_bondings[idx] for idx in keep_d]
                    new_top_cutoff = max(1, len(new_masks) - max(0, int(protect_top_layers)))
                    if keep_d[0] != 0:
                        new_bondings[0] = orig_base_b
                    remapped_p = []
                    for p in new_pen:
                        hi = int(p.get("host_layer_idx", -1))
                        if hi in remap_d:
                            pc = dict(p)
                            pc["host_layer_idx"] = remap_d[hi]
                            remapped_p.append(pc)
                        elif 0 <= fallback_pos < len(new_masks):
                            pc = dict(p)
                            pc["host_layer_idx"] = fallback_pos
                            remapped_p.append(pc)
                    new_pen = remapped_p
                    mp_new_set = {remap_d[idx] for idx in mp_new_set if idx in remap_d}
                    amodal_new_set = {remap_d[idx] for idx in amodal_new_set if idx in remap_d}
                    pruned_layers += 1
                    changed_dup = True
                    break

    # Preserve contour_relief non-interpenetration and single-step foam clearance (sl == 1) post-hardening
    new_top_cutoff = min(len(new_masks), len(new_bondings), max(1, len(new_masks) - max(0, int(protect_top_layers))))
    if eff_style == "contour_relief" and len(new_masks) >= 4:
        foam_int_idxs = [
            fi for fi in range(1, new_top_cutoff)
            if fi not in mp_new_set and str(new_bondings[fi]).upper() == "FOAM_TAPE"
        ]
        glow_cut_cr = (new_masks[0] > 0) & (~(new_masks[1] > 0))
        r_gap_px = max(2, int(round(0.65 * max(float(ppm), 1.0))))
        k_gap_cr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_gap_px + 1, 2 * r_gap_px + 1))
        if foam_int_idxs:
            top_f = foam_int_idxs[-1]
            m_tf = new_masks[top_f] > 0
            m_tf_dil = cv2.dilate(m_tf.astype(np.uint8), k_gap_cr) > 0
            tf_area = max(1, int(m_tf.sum()))
            h_tf = None
            if top_f == new_top_cutoff - 1:
                for hj in range(top_f - 1, 0, -1):
                    if hj in mp_new_set or str(new_bondings[hj]).upper() != "FLAT_GLUE":
                        continue
                    mhj = new_masks[hj] > 0
                    if mhj.any() and float((mhj & m_tf).sum()) / float(tf_area) >= 0.85:
                        h_tf = hj
                        break
            if h_tf is not None:
                mh_tf = new_masks[h_tf] > 0
                if (m_tf_dil & (~mh_tf)).any():
                    fill_tf = mh_tf | (m_tf_dil & (~glow_cut_cr) & (new_masks[0] > 0))
                    r_tf_chk = 0.50 * (float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) + 0.14) * max(float(ppm), 1e-6)
                    er_tf_thr = max(1.5, r_tf_chk + 0.5)
                    sup_tf = (new_masks[0] > 0) & (~glow_cut_cr)
                    for _ in range(4):
                        ft_u8 = fill_tf.astype(np.uint8)
                        dt_ft = cv2.distanceTransform(np.pad(ft_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
                        er_ft = (dt_ft >= er_tf_thr).astype(np.uint8)
                        rt_ft, rm_ft, cb_ft, ca_ft, ext_ft, _ = _find_bg_void_merges(ft_u8, er_ft, ppm, pad=2)
                        if rt_ft <= 0:
                            break
                        rw_ft = _extract_local_ring_pinch_web(ft_u8, er_ft, rm_ft, cb_ft[2:-2, 2:-2], ca_ft[2:-2, 2:-2], r_tf_chk * 2.0, ext_ft)
                        if not rw_ft.any():
                            break
                        wd_ft = (cv2.dilate(rw_ft.astype(np.uint8), k_3x3) > 0) & sup_tf
                        if not wd_ft.any():
                            break
                        fill_tf = fill_tf | wd_ft
                    n4_f, cc4_f, st4_f, _ = cv2.connectedComponentsWithStats(fill_tf.astype(np.uint8), connectivity=4)
                    if n4_f > 2:
                        b4_f = 1 + int(np.argmax([int(st4_f[lb, cv2.CC_STAT_AREA]) for lb in range(1, n4_f)]))
                        fill_tf = (cc4_f == b4_f)
                    if fill_tf.any():
                        new_masks[h_tf] = fill_tf
                for fj in range(h_tf + 1, top_f):
                    if fj in mp_new_set or str(new_bondings[fj]).upper() != "FLAT_GLUE":
                        continue
                    mj = new_masks[fj] > 0
                    if not mj.any():
                        continue
                    ov_tf_frac = float((mj & m_tf).sum()) / float(tf_area)
                    if ov_tf_frac < 0.45 and (mj & m_tf_dil).any():
                        cj = _keep_largest_cc(mj & (~m_tf_dil))
                        if cj.any() and float(cj.sum()) >= 0.45 * float(mj.sum()):
                            n4_c, cc4_c, st4_c, _ = cv2.connectedComponentsWithStats(cj.astype(np.uint8), connectivity=4)
                            if n4_c > 2:
                                b4_c = 1 + int(np.argmax([int(st4_c[lb, cv2.CC_STAT_AREA]) for lb in range(1, n4_c)]))
                                cj = (cc4_c == b4_c)
                            new_masks[fj] = cj
        for fj in range(2, new_top_cutoff):
            if fj in mp_new_set or str(new_bondings[fj]).upper() != "FLAT_GLUE":
                continue
            mj = new_masks[fj] > 0
            m_prev = new_masks[fj - 1] > 0
            if not mj.any() or not m_prev.any():
                continue
            if str(new_bondings[fj - 1]).upper() == "FLAT_GLUE":
                ov_p_frac = float((mj & m_prev).sum()) / float(max(1, int(mj.sum())))
                if ov_p_frac >= 0.95 and (mj & (~m_prev)).any():
                    clamped_j = _keep_largest_cc(mj & m_prev)
                    if clamped_j.any() and float(clamped_j.sum()) >= 0.90 * float(mj.sum()):
                        new_masks[fj] = clamped_j
                        mj = clamped_j
                elif (fj - 1) not in mp_new_set and (not _is_frame_anchored_mask(mj)) and int(m_prev.sum()) >= int(1.5 * float(mj.sum())) and (mj & (~m_prev)).any():
                    m_base_p = new_masks[fj - 2] > 0
                    ext_p = m_prev | (mj & m_base_p & (~glow_cut_cr))
                    if ext_p.any():
                        new_masks[fj - 1] = _keep_largest_cc(ext_p)
                        m_prev = new_masks[fj - 1] > 0
            if (
                (fj - 1) not in mp_new_set
                and str(new_bondings[fj - 1]).upper() == "FLAT_GLUE"
                and (not _is_frame_anchored_mask(m_prev))
                and int(m_prev.sum()) < int(0.45 * float(mj.sum()))
            ):
                mj_dil = cv2.dilate(mj.astype(np.uint8), k_gap_cr) > 0
                ov_prev_d = m_prev & mj_dil
                if ov_prev_d.any() and float(ov_prev_d.sum()) <= 0.25 * float(m_prev.sum()):
                    tp = _keep_largest_cc(m_prev & (~mj_dil))
                    if tp.any() and float(tp.sum()) >= 0.75 * float(m_prev.sum()):
                        new_masks[fj - 1] = tp

    log = {
        "pruned_ghost_layers": pruned_layers,
        "reinforced_iterations": reinforced_count,
        "hero_iou_rollbacks": int(hero_iou_rollbacks),
        "layers_before": n_orig,
        "layers_after": len(new_masks),
        "kept_indices": list(kept_orig_idxs),
        "multipiece_layer_indices": sorted(mp_new_set),
        "amodal_protected_indices": sorted(amodal_new_set),
    }
    return new_masks, new_colors, new_bondings, new_pen, log


def compile_and_certify_peel_safe_svg(stack_res, raw_svg, hard_svg, target_w_mm, target_h_mm,
                                      min_neck_mm=1.0, max_feedback_passes=2, protect_bboxes_px=None):
    """Compile SVG, harden drag-blade, and close any post-Potrace peel fractures via SVG-feedback bridges."""
    from .exact_frame_fit_v2 import compile_exact_scale_svg_v2  # noqa: E402
    from .svg_drag_blade_hardener import harden_svg_for_drag_blade  # noqa: E402

    H, W = stack_res["masks"][0].shape
    ppm = float(stack_res["ppm"])
    base_sheet = stack_res["masks"][0]
    protect_zone = np.zeros((H, W), dtype=bool)
    for bx1, by1, bx2, by2 in (protect_bboxes_px or []):
        x1, y1 = max(0, int(bx1) - 2), max(0, int(by1) - 2)
        x2, y2 = min(W, int(bx2) + 2), min(H, int(by2) + 2)
        if x2 > x1 and y2 > y1:
            protect_zone[y1:y2, x1:x2] = True

    thick_px = max(4, int(round(1.25 * ppm)))
    passes_used = 0
    peel = None
    for p_idx in range(max_feedback_passes + 1):
        compile_exact_scale_svg_v2(stack_res, raw_svg, target_w_mm, target_h_mm)
        harden_svg_for_drag_blade(raw_svg, hard_svg)
        peel = audit_svg_peel_integrity(hard_svg, min_neck_mm=min_neck_mm, return_masks=True)
        passes_used = p_idx
        if peel["pass_peel"] or p_idx == max_feedback_passes:
            break

        frags_map = peel.get("failing_layer_fragments", {})
        if not frags_map:
            break
        for lidx, (main_svg, frag_list) in frags_map.items():
            if lidx >= len(stack_res["masks"]):
                continue
            m_u8 = stack_res["masks"][lidx].astype(np.uint8)
            if cv2.connectedComponents(m_u8, connectivity=8)[0] > 2:
                continue
            main_r = cv2.resize(main_svg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            main_pts = np.argwhere(main_r & (~protect_zone) if (main_r & (~protect_zone)).any() else main_r)
            if len(main_pts) == 0:
                continue
            mp = main_pts[::max(1, len(main_pts) // 250)]
            is_fa_l = (
                lidx > 0
                and bool(base_sheet[0, 0] and base_sheet[0, -1] and base_sheet[-1, 0] and base_sheet[-1, -1])
                and sum(
                    1
                    for c in (
                        float(m_u8[0, :].mean()),
                        float(m_u8[-1, :].mean()),
                        float(m_u8[:, 0].mean()),
                        float(m_u8[:, -1].mean()),
                    )
                    if c >= 0.80
                ) >= 3
            )
            p2_c = max(ppm * ppm, 1e-6)
            for fg in frag_list:
                fg_r = cv2.resize(fg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                fg_pts = np.argwhere(fg_r)
                if len(fg_pts) == 0:
                    continue
                # Prune tiny (<70 mm^2) detached non-hero specks on frame_anchored layers instead of stamping blunt tabs
                fg_area_mm2 = float(len(fg_pts)) / p2_c
                if is_fa_l and fg_area_mm2 < 70.0 and not (fg_r & protect_zone).any():
                    k_pr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.1 * ppm)) | 1),) * 2)
                    cand_pr = (m_u8 > 0) & (~((cv2.dilate(fg_r.astype(np.uint8), k_pr) > 0) & (~main_r)))
                    if cand_pr.any():
                        cand_keep = _keep_largest_cc(cand_pr)
                        if int((m_u8 > 0).sum()) - int(cand_keep.sum()) <= max(80, int(round(3.0 * len(fg_pts)))):
                            m_u8 = cand_keep.astype(np.uint8)
                            continue
                sp = fg_pts[::max(1, len(fg_pts) // 120)]
                dy = sp[:, None, 0].astype(np.float32) - mp[None, :, 0].astype(np.float32)
                dx = sp[:, None, 1].astype(np.float32) - mp[None, :, 1].astype(np.float32)
                dist_mm = np.hypot(dy, dx) / max(ppm, 1e-6)
                if is_fa_l:
                    down_stal = (dy > 0.0) & (np.abs(dy) > 1.15 * np.abs(dx))
                    score = dist_mm + np.where(down_stal, 2.5, 0.0)
                    si, mi = np.unravel_index(int(np.argmin(score)), score.shape)
                else:
                    si, mi = np.unravel_index(int(np.argmin(dist_mm)), dist_mm.shape)
                y1, x1 = int(sp[si, 0]), int(sp[si, 1])
                y2, x2 = int(mp[mi, 0]), int(mp[mi, 1])
                line_m = np.zeros((H, W), dtype=np.uint8)
                cv2.line(line_m, (x1, y1), (x2, y2), 1, thickness=thick_px)
                m_u8[(line_m > 0) & base_sheet & (~protect_zone)] = 1
            stack_res["masks"][lidx] = _keep_largest_cc(m_u8 > 0)

    return peel, passes_used
