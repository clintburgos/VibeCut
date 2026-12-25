import os
"""
Stacked-Window Painter v5 (Round 21): keyline absorption, sub-kerf Mode-B pen text, and geodesic auto-bonding.

Modules (one sentence each):
  detect_subkerf_text    - locate sub-kerf text (<14mm) via Vision OCR and extract ink color, mask, and arc.
  clean_labels_v5        - absorb sub-kerf text, global vector keylines, and boundary AA while preserving same-side strokes.
  attach_pen_text_to_host- convert sub-kerf text boxes into Hershey Mode-B pen polylines anchored >=1mm inside host sheets.
  select_auto_bondings   - assign FOAM_TAPE vs FLAT_GLUE per sheet using geodesic cantilever (<=28mm) and height (<=18mm).
  paint_stack_v5         - end-to-end Round 21 extractor returning sheets, bondings, pen paths, and ornate cutwork option.
"""

import sys

import cv2
import numpy as np
from scipy import ndimage


from .cardstock_r13_core import _zhang_suen_thinning as _thin, rgb_to_true_lab, true_lab_to_rgb_hex  # noqa: E402
from .geom_ops import _geodesic_bfs_dist_mm  # noqa: E402
from .r19_core import hershey_text_to_polylines  # noqa: E402
from .vision_cli import run_vision_ocr_cli  # noqa: E402
from .stack_painter import (  # noqa: E402
    _disk,
    build_sheets,
    composite_flat,
    detect_carrier,
    flatten_and_quantize,
    grow_layers,
    merge_thin_layers,
)


def detect_subkerf_text(img_rgb, ppm, max_box_h_mm=14.0, min_conf=0.75):
    """Locate sub-kerf text (<14mm) via Vision OCR and extract ink color, mask, and optional baseline arc."""
    H, W = img_rgb.shape[:2]
    ocr = run_vision_ocr_cli(img_rgb)
    if not ocr:
        return []
    lab_full = rgb_to_true_lab(img_rgb)
    out = []
    for det in ocr:
        txt = str(det.get("text", "")).strip()
        conf = float(det.get("confidence", 0.0))
        if conf < min_conf or len(txt) < 2:
            continue
        bx1, by1, bx2, by2 = [float(v) for v in det["bbox"]]
        h_mm = (by2 - by1) * H / float(ppm)
        if h_mm >= max_box_h_mm or h_mm < 1.5:
            continue
        x1 = max(0, int(np.floor(bx1 * W)) - 2)
        y1 = max(0, int(np.floor(by1 * H)) - 2)
        x2 = min(W, int(np.ceil(bx2 * W)) + 2)
        y2 = min(H, int(np.ceil(by2 * H)) + 2)
        if x2 - x1 < 6 or y2 - y1 < 4:
            continue
        l_box = lab_full[y1:y2, x1:x2, 0]
        med_l = float(np.median(l_box))
        fg_box = (l_box < med_l - 12.0) if med_l > 55.0 else (l_box > med_l + 12.0)
        if int(fg_box.sum()) < 6:
            fg_box = (l_box < med_l - 6.0) if med_l > 55.0 else (l_box > med_l + 6.0)
        if int(fg_box.sum()) < 4:
            continue
        rgb_fg = img_rgb[y1:y2, x1:x2][fg_box]
        med_rgb = np.median(rgb_fg, axis=0).astype(int)
        ink_hex = f"#{med_rgb[0]:02X}{med_rgb[1]:02X}{med_rgb[2]:02X}"

        ys_fg, xs_fg = np.where(fg_box)
        tx1, tx2 = x1 + int(xs_fg.min()), x1 + int(xs_fg.max()) + 1
        ty1, ty2 = y1 + int(ys_fg.min()), y1 + int(ys_fg.max()) + 1
        fg_mask = np.zeros((H, W), dtype=bool)
        fg_mask[y1:y2, x1:x2] = fg_box

        arc_coeffs = None
        if (tx2 - tx1) / float(ppm) > 20.0:
            us, dys = [], []
            y_mid = 0.5 * (ty1 + ty2)
            for si in range(5):
                sx1 = tx1 + int(round(si * (tx2 - tx1) / 5.0))
                sx2 = tx1 + int(round((si + 1) * (tx2 - tx1) / 5.0))
                sub = fg_mask[ty1:ty2, sx1:sx2]
                if sub.any():
                    sy_vals = np.where(sub)[0] + ty1
                    us.append((si + 0.5) / 5.0)
                    dys.append((float(np.median(sy_vals)) - y_mid) / float(ppm))
            if len(us) == 5 and (max(dys) - min(dys)) > 1.0:
                a, b, c = np.polyfit(us, dys, 2)
                arc_coeffs = (float(a), float(b), float(c))

        out.append({
            "text": txt, "conf": conf, "ink_hex": ink_hex,
            "bbox_px": (tx1, ty1, tx2, ty2), "fg_mask": fg_mask, "arc_coeffs": arc_coeffs,
        })
    return out


def clean_labels_v5(labels, ppm, centers, text_boxes=None, min_area_mm2=1.5, min_width_mm=0.80,
                    stroke_min_len_mm=2.2, stroke_min_dE=20.0):
    """Absorb sub-kerf text, global vector keylines, and boundary AA while preserving same-side feature strokes."""
    H, W = labels.shape
    lab = labels.copy()
    a_px = min_area_mm2 * ppm * ppm
    r_s = max(1, int(np.ceil(0.5 * min_width_mm * ppm)))
    k_w = _disk(round(0.5 * min_width_mm * ppm))
    k3 = np.ones((3, 3), np.uint8)

    # Identify global keyline colors (high sliver ratio + non-trivial area, e.g. comic/vector outlines)
    keyline_cols = set()
    total_px = float(H * W)
    for c in np.unique(lab):
        m = lab == c
        opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k_w).astype(bool)
        sr = float((m & ~opened).sum()) / max(int(m.sum()), 1)
        af = float(m.sum()) / total_px
        if sr >= 0.85 and af >= 0.03:
            keyline_cols.add(int(c))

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


def attach_pen_text_to_host(masks_b2f, pad_px, ppm, text_boxes, min_clear_mm=1.0):
    """Convert sub-kerf text boxes into Hershey Mode-B pen polylines anchored >=1mm inside their host sheet."""
    if not text_boxes:
        return []
    H, W = masks_b2f[0].shape
    edts_mm = [
        np.maximum(0.0, ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1] - 0.5) / float(ppm)
        for m in masks_b2f
    ]
    out = []
    for tb in text_boxes:
        tx1, ty1, tx2, ty2 = tb["bbox_px"]
        cx = int(np.clip(round(0.5 * (tx1 + tx2) + pad_px), 0, W - 1))
        cy = int(np.clip(round(0.5 * (ty1 + ty2) + pad_px), 0, H - 1))
        x0_mm = (tx1 + pad_px) / float(ppm)
        y0_mm = (ty1 + pad_px) / float(ppm)
        bw_mm = max(4.0, (tx2 - tx1) / float(ppm))
        bh_mm = max(2.0, (ty2 - ty1) / float(ppm))

        # Frontmost visible sheet at text center, falling back deeper only if edge clearance < 1mm
        vis_idx = 0
        for idx in range(len(masks_b2f) - 1, -1, -1):
            if masks_b2f[idx][cy, cx]:
                vis_idx = idx
                break

        chosen = None
        for hidx in range(vis_idx, -1, -1):
            if not masks_b2f[hidx][cy, cx]:
                continue
            for sc in (1.0, 0.85, 0.72):
                bh_try = bh_mm * sc
                y0_try = y0_mm + 0.5 * (bh_mm - bh_try)
                pls_mm = hershey_text_to_polylines(
                    tb["text"], x0_mm, y0_try, bw_mm * (0.96 if sc < 1.0 else 1.0), bh_try,
                    arc_coeffs=tb["arc_coeffs"], min_cap_h_mm=1.4,
                )
                if not pls_mm:
                    continue
                ok = True
                for pl in pls_mm:
                    xs = np.clip(np.round(pl[:, 0] * ppm).astype(int), 0, W - 1)
                    ys = np.clip(np.round(pl[:, 1] * ppm).astype(int), 0, H - 1)
                    if float(edts_mm[hidx][ys, xs].min()) < min_clear_mm:
                        ok = False
                        break
                if ok:
                    chosen = (hidx, [pl * float(ppm) for pl in pls_mm])
                    break
            if chosen is not None:
                break
        if chosen is not None:
            h_idx_c, pls_px = chosen
            is_display_header = bh_mm >= 4.5
            final_pls = list(pls_px)
            if is_display_header:
                # Double-pass bold horizontal stroke thickening (+0.26mm) gives Cricut Joy 1.0mm marker rich display weight!
                dx_bold = 0.26 * float(ppm)
                for pl in pls_px:
                    shifted = np.asarray(pl, dtype=np.float64).copy()
                    shifted[:, 0] = np.clip(shifted[:, 0] + dx_bold, 0, W - 1)
                    xs_s = np.clip(np.round(shifted[:, 0]).astype(int), 0, W - 1)
                    ys_s = np.clip(np.round(shifted[:, 1]).astype(int), 0, H - 1)
                    if float(edts_mm[h_idx_c][ys_s, xs_s].min()) >= min_clear_mm * 0.85:
                        final_pls.append(shifted)
            out.append({
                "host_layer_idx": h_idx_c,
                "color": tb["ink_hex"],
                "width_mm": 1.05 if is_display_header else 0.75,
                "polylines_px": final_pls,
                "text": tb["text"],
                "bbox_px": tb["bbox_px"],
            })
    return out


def select_auto_bondings(masks_b2f, ppm, foam_thick_mm=0.8, paper_thick_mm=0.25,
                         max_stack_mm=18.0, max_cantilever_mm=28.0, dot_d_mm=2.5, ds_factor=4):
    """Assign FOAM_TAPE vs FLAT_GLUE per sheet using geodesic cantilever (<=28mm) and height (<=18mm)."""
    H, W = masks_b2f[0].shape
    h_ds, w_ds = max(32, H // ds_factor), max(32, W // ds_factor)
    ppm_ds = float(ppm) / float(ds_factor)
    bondings = ["BASE"]
    cum_h = paper_thick_mm
    r_margin_mm = dot_d_mm * 0.5 + 0.25

    for i in range(1, len(masks_b2f)):
        m_ds = cv2.resize(masks_b2f[i].astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
        sup_ds = cv2.resize(masks_b2f[i - 1].astype(np.uint8), (w_ds, h_ds), interpolation=cv2.INTER_NEAREST).astype(bool)
        ov_ds = m_ds & sup_ds
        edt_ov = np.maximum(0.0, ndimage.distance_transform_edt(np.pad(ov_ds, 1, constant_values=False))[1:-1, 1:-1] - 0.5) / ppm_ds
        safe_dot = edt_ov >= (r_margin_mm + 0.18)
        safe_pct = 100.0 * float(safe_dot.sum()) / max(int(m_ds.sum()), 1)
        if safe_pct < 6.0 or (cum_h + paper_thick_mm + foam_thick_mm) > max_stack_mm:
            bondings.append("FLAT_GLUE")
            cum_h += paper_thick_mm
            continue

        # Seed with perimeter foam strip (outer 12mm margin where safe) + up to 40 greedy interior dots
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


def paint_stack_v5(img_rgb, w_mm, K=None, min_area_mm2=1.5, min_width_mm=0.80, pad_mm=5.0,
                   depth=None, max_layers=14, keep_strokes=True, ornate=False, ornate_style="art_deco_lattice"):
    """End-to-end Round 21 extractor returning sheets, auto-bondings, Mode-B pen paths, and optional ornate filigree."""
    from .depth_helper import compute_depth_anything_v2

    H, W = img_rgb.shape[:2]
    ppm = W / float(w_mm)
    labels, centers, q_err = flatten_and_quantize(img_rgb, ppm, K=K)
    text_boxes = detect_subkerf_text(img_rgb, ppm)
    labels, keyline_cols = clean_labels_v5(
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
        from .ornate_cutwork import carve_ornate_filigree
        masks, ornate_chunks = carve_ornate_filigree(masks, ppm, text_boxes=text_boxes, pad_px=pad, style=ornate_style)

    pen_draw_paths = attach_pen_text_to_host(masks, pad, ppm, text_boxes)
    bondings = select_auto_bondings(masks, ppm)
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


def composite_flat_v5(masks_b2f, colors_b2f, pad_px=0, pen_draw_paths=None, bg=(255, 255, 255)):
    """Paint sheets back->front onto white with Mode-B pen strokes on their host layers; crop hidden margin."""
    H, W = masks_b2f[0].shape
    out = np.full((H, W, 3), bg, dtype=np.uint8)
    by_host = {}
    for pg in (pen_draw_paths or []):
        by_host.setdefault(int(pg["host_layer_idx"]), []).append(pg)
    for i, (m, c) in enumerate(zip(masks_b2f, colors_b2f)):
        h = c.lstrip("#")
        out[m] = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
        for pg in by_host.get(i, []):
            hc = pg["color"].lstrip("#")
            bgr = (int(hc[0:2], 16), int(hc[2:4], 16), int(hc[4:6], 16))
            for pl in pg["polylines_px"]:
                pts = np.round(pl).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(out, [pts], False, bgr, 2, lineType=cv2.LINE_AA)
    return out[pad_px:-pad_px, pad_px:-pad_px] if pad_px else out
