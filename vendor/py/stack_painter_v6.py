import os
"""
Stacked-Window Painter v6 (Round 22): Lab-guarded keyline absorption, area-preserving auto-bonding, and OCR line de-overlap.

Modules (one sentence each):
  clean_labels_v6           - absorb sub-kerf text and dark/neutral global keylines without touching vivid petals.
  attach_pen_text_to_host_v6- enforce >=0.9mm vertical leading between stacked OCR lines before Mode-B pen placement.
  select_auto_bondings_v6   - use area-preserving downsampling (INTER_AREA) so thin struts stay connected in geodesic BFS.
  paint_stack_v6            - end-to-end Round 22 extractor with Ornate Cutwork v2 option.
"""

import sys

import cv2
import numpy as np
from scipy import ndimage


from .cardstock_r13_core import _zhang_suen_thinning as _thin, true_lab_to_rgb_hex  # noqa: E402
from .geom_ops import _geodesic_bfs_dist_mm  # noqa: E402
from .stack_painter import (  # noqa: E402
    _disk,
    build_sheets,
    detect_carrier,
    flatten_and_quantize,
    grow_layers,
    merge_thin_layers,
)
from .stack_painter_v5 import attach_pen_text_to_host, composite_flat_v5, detect_subkerf_text  # noqa: E402


def clean_labels_v6(labels, ppm, centers, text_boxes=None, min_area_mm2=1.5, min_width_mm=0.80,
                    stroke_min_len_mm=2.2, stroke_min_dE=20.0):
    """Absorb sub-kerf text, dark/neutral global keylines (L*<55, chroma<24), and boundary AA."""
    H, W = labels.shape
    lab = labels.copy()
    a_px = min_area_mm2 * ppm * ppm
    r_s = max(1, int(np.ceil(0.5 * min_width_mm * ppm)))
    k_w = _disk(round(0.5 * min_width_mm * ppm))
    k3 = np.ones((3, 3), np.uint8)

    keyline_cols = set()
    total_px = float(H * W)
    for c in np.unique(lab):
        c_int = int(c)
        m = lab == c_int
        opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k_w).astype(bool)
        sr = float((m & ~opened).sum()) / max(int(m.sum()), 1)
        af = float(m.sum()) / total_px
        if centers is not None:
            Ls, a_s, b_s = centers[c_int]
            is_dark_neutral = float(Ls) < 55.0 and float(np.hypot(a_s, b_s)) < 24.0
        else:
            is_dark_neutral = False
        if sr >= 0.85 and af >= 0.03 and is_dark_neutral:
            keyline_cols.add(c_int)

    unknown = np.zeros(lab.shape, dtype=bool)
    if text_boxes:
        for tb in text_boxes:
            x1, y1, x2, y2 = tb["bbox_px"]
            y1c, y2c = max(0, y1 - 2), min(H, y2 + 2)
            x1c, x2c = max(0, x1 - 2), min(W, x2 + 2)
            sub_fg = cv2.dilate(tb["fg_mask"][y1c:y2c, x1c:x2c].astype(np.uint8), k3).astype(bool)
            unknown[y1c:y2c, x1c:x2c] |= sub_fg

    strokes = []
    for c in np.unique(lab):
        c_int = int(c)
        m = lab == c_int
        opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k_w).astype(bool)
        sliver = m & ~opened & ~unknown
        if c_int in keyline_cols:
            unknown |= sliver
        elif centers is not None and sliver.any():
            sk_all = _thin(sliver, max_iters=max(8, int(np.ceil(1.2 * ppm)) + 2))
            n_s, cc_s, st_s, _ = cv2.connectedComponentsWithStats(sliver.astype(np.uint8), connectivity=8)
            ring_src = cv2.dilate(sliver.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~m
            for i in range(1, n_s):
                if st_s[i, cv2.CC_STAT_AREA] < 0.6 * ppm:
                    continue
                x0, y0, w0, h0 = st_s[i, :4]
                y1, y2 = max(0, y0 - 3), min(H, y0 + h0 + 3)
                x1, x2 = max(0, x0 - 3), min(W, x0 + w0 + 3)
                comp_c = cc_s[y1:y2, x1:x2] == i
                sk_c = sk_all[y1:y2, x1:x2] & comp_c
                if sk_c.sum() / ppm < stroke_min_len_mm:
                    continue
                nb = lab[y1:y2, x1:x2][ring_src[y1:y2, x1:x2]]
                nb = nb[(nb >= 0) & (~np.isin(nb, list(keyline_cols)))] if keyline_cols else nb[nb >= 0]
                if nb.size == 0:
                    continue
                bc = np.bincount(nb)
                nbc = int(bc.argmax())
                dom_frac = float(bc[nbc]) / float(nb.size)
                if dom_frac >= 0.78 and np.linalg.norm(centers[c_int] - centers[nbc]) >= stroke_min_dE:
                    sm_full = np.zeros_like(sliver)
                    sm_full[y1:y2, x1:x2] = cv2.dilate(sk_c.astype(np.uint8), _disk(r_s)).astype(bool)
                    strokes.append((c_int, sm_full))
                    sliver[y1:y2, x1:x2] &= ~comp_c
            unknown |= sliver
        n, cc, st, _ = cv2.connectedComponentsWithStats(opened.astype(np.uint8), connectivity=8)
        small = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < a_px]
        if small:
            unknown |= np.isin(cc, small)

    if unknown.any() and not unknown.all():
        _, (iy, ix) = ndimage.distance_transform_edt(unknown, return_indices=True)
        lab = lab[iy, ix]
    for c_int, sm in strokes:
        lab[sm] = c_int
    return lab, sorted(keyline_cols)


def attach_pen_text_to_host_v6(masks_b2f, pad_px, ppm, text_boxes, min_clear_mm=1.0):
    """Enforce >=0.9mm vertical leading between overlapping OCR lines before Mode-B pen placement."""
    if not text_boxes:
        return []
    adj = [dict(tb, bbox_px=tuple(tb["bbox_px"])) for tb in text_boxes]
    adj.sort(key=lambda t: t["bbox_px"][1])
    for i in range(len(adj) - 1):
        ax1, ay1, ax2, ay2 = adj[i]["bbox_px"]
        bx1, by1, bx2, by2 = adj[i + 1]["bbox_px"]
        x_ov = min(ax2, bx2) - max(ax1, bx1)
        min_w = min(ax2 - ax1, bx2 - bx1)
        if x_ov > 0.3 * max(min_w, 1) and (by1 - ay2) < 1.0 * ppm:
            mid_y = 0.5 * (ay2 + by1)
            new_ay2 = int(round(mid_y - 0.45 * ppm))
            new_by1 = int(round(mid_y + 0.45 * ppm))
            if new_ay2 > ay1 + int(round(1.5 * ppm)) and by2 > new_by1 + int(round(1.5 * ppm)):
                adj[i]["bbox_px"] = (ax1, ay1, ax2, new_ay2)
                adj[i + 1]["bbox_px"] = (bx1, new_by1, bx2, by2)
    return attach_pen_text_to_host(masks_b2f, pad_px, ppm, adj, min_clear_mm=min_clear_mm)


def select_auto_bondings_v6(masks_b2f, ppm, foam_thick_mm=0.8, paper_thick_mm=0.25,
                            max_stack_mm=18.0, max_cantilever_mm=28.0, dot_d_mm=2.5, ds_factor=4):
    """Assign FOAM_TAPE vs FLAT_GLUE using area-preserving downsampling so thin struts stay connected."""
    H, W = masks_b2f[0].shape
    h_ds, w_ds = max(32, H // ds_factor), max(32, W // ds_factor)
    ppm_ds = float(ppm) / float(ds_factor)
    bondings = ["BASE"]
    cum_h = paper_thick_mm
    r_margin_mm = dot_d_mm * 0.5 + 0.25

    for i in range(1, len(masks_b2f)):
        m_ds = cv2.resize(masks_b2f[i].astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.15
        ov_ds = cv2.resize((masks_b2f[i] & masks_b2f[i - 1]).astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.85
        edt_ov = np.maximum(0.0, ndimage.distance_transform_edt(np.pad(ov_ds, 1, constant_values=False))[1:-1, 1:-1] - 0.5) / ppm_ds
        safe_dot = edt_ov >= (r_margin_mm + 0.18)
        safe_pct = 100.0 * float(safe_dot.sum()) / max(int(m_ds.sum()), 1)
        if safe_pct < 6.0 or (cum_h + paper_thick_mm + foam_thick_mm) > max_stack_mm:
            bondings.append("FLAT_GLUE")
            cum_h += paper_thick_mm
            continue

        edge_band = np.zeros((h_ds, w_ds), dtype=bool)
        bm = max(2, int(round(12.0 * ppm_ds)))
        edge_band[:bm, :], edge_band[-bm:, :], edge_band[:, :bm], edge_band[:, -bm:] = True, True, True, True
        strip_seeds = safe_dot & edge_band
        if strip_seeds.any():
            ys_s, xs_s = np.where(strip_seeds)
            seeds = list(zip(ys_s[::2].tolist(), xs_s[::2].tolist()))
            occ = strip_seeds.copy()
        else:
            ys_s, xs_s = np.where(safe_dot)
            cy0, cx0 = int(ys_s[len(ys_s) // 2]), int(xs_s[len(xs_s) // 2])
            seeds = [(cy0, cx0)]
            occ = np.zeros((h_ds, w_ds), dtype=bool)
            occ[max(0, cy0 - 2):cy0 + 3, max(0, cx0 - 2):cx0 + 3] = True
        for _ in range(40):
            gdist = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
            fin = m_ds & np.isfinite(gdist)
            if np.any(fin) and float(gdist[fin].max()) <= max_cantilever_mm:
                break
            cand = safe_dot & np.isfinite(gdist) & ~occ
            if not np.any(cand):
                break
            vals = np.where(cand, gdist, -1.0)
            sy, sx = divmod(int(np.argmax(vals)), w_ds)
            if float(vals[sy, sx]) <= max_cantilever_mm * 0.45:
                break
            seeds.append((sy, sx))
            occ[max(0, sy - 2):sy + 3, max(0, sx - 2):sx + 3] = True
        gdist_f = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
        unreach = int((m_ds & ~np.isfinite(gdist_f)).sum())
        fin_f = m_ds & np.isfinite(gdist_f)
        max_geo = float(gdist_f[fin_f].max()) if np.any(fin_f) else 999.0
        if unreach > 0 or max_geo > max_cantilever_mm:
            bondings.append("FLAT_GLUE")
            cum_h += paper_thick_mm
        else:
            bondings.append("FOAM_TAPE")
            cum_h += paper_thick_mm + foam_thick_mm
    return bondings


def paint_stack_v6(img_rgb, w_mm, K=None, min_area_mm2=1.5, min_width_mm=0.80, pad_mm=5.0,
                   depth=None, max_layers=14, keep_strokes=True, ornate=False):
    """End-to-end Round 22 extractor returning sheets, auto-bondings, Mode-B pen paths, and optional Ornate v2."""
    from .depth_helper import compute_depth_anything_v2

    H, W = img_rgb.shape[:2]
    ppm = W / float(w_mm)
    labels, centers, q_err = flatten_and_quantize(img_rgb, ppm, K=K)
    text_boxes = detect_subkerf_text(img_rgb, ppm)
    labels, keyline_cols = clean_labels_v6(
        labels, ppm, centers=centers if keep_strokes else None, text_boxes=text_boxes,
        min_area_mm2=min_area_mm2, min_width_mm=min_width_mm,
    )
    is_diecut, _, diecut_carrier = detect_carrier(img_rgb, labels, centers)
    if depth is None:
        depth = compute_depth_anything_v2(img_rgb)
    depth = (depth - depth.min()) / max(float(depth.max() - depth.min()), 1e-6)

    pad = 0 if is_diecut else max(2, int(round(pad_mm * ppm)))
    if is_diecut:
        carrier = diecut_carrier
        lab_p = np.where(carrier, labels, -1)
        dep_p = depth
        seed = np.zeros_like(carrier)
    else:
        lab_p = np.pad(labels, pad, mode="constant", constant_values=-1)
        dep_p = np.pad(depth, pad, mode="constant", constant_values=1.0)
        carrier = np.ones(lab_p.shape, dtype=bool)
        seed = lab_p < 0

    layers, rmap = grow_layers(lab_p, dep_p, seed)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=120.0, max_dE=18.0, max_layers=None, hard_max_layers=16)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=45.0, max_dE=22.0, max_layers=max_layers, hard_max_layers=16)
    sheets = build_sheets(rmap, layers, seed, carrier, ppm, min_strut_mm=1.0)
    hexes = [true_lab_to_rgb_hex(centers[c])[1] for c, _ in layers]

    masks = sheets[::-1]
    colors = hexes[::-1]
    ornate_chunks = 0
    if ornate:
        from .ornate_cutwork_v2 import carve_ornate_filigree_v2
        masks, ornate_chunks = carve_ornate_filigree_v2(masks, colors, img_rgb, ppm, text_boxes=text_boxes, pad_px=pad)

    pen_draw_paths = attach_pen_text_to_host_v6(masks, pad, ppm, text_boxes)
    bondings = select_auto_bondings_v6(masks, ppm)
    n = len(masks)
    pieces = [cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1 for m in masks]
    return {
        "masks": masks, "colors": colors,
        "names": [f"L{i:02d}_{'Back' if i == 0 else 'Sheet'}_{colors[i].lstrip('#')}" for i in range(n)],
        "forced_modes": bondings, "pen_draw_paths": pen_draw_paths,
        "text_boxes": text_boxes, "keyline_colors_absorbed": len(keyline_cols),
        "ornate_chunks_carved": ornate_chunks,
        "ppm": ppm, "pad_px": pad, "is_diecut": is_diecut, "carrier": carrier,
        "quant_mean_dE": round(q_err, 2), "pieces_back_to_front": pieces,
        "w_mm": w_mm + 2 * (0 if is_diecut else pad_mm),
    }
