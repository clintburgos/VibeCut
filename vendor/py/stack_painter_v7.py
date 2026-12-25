import os
"""
Stacked-Window Painter v7 (Round 23): depth-first 3D ordering, keyline-adaptive stroke preservation, and E08-safe auto-bonding.

Modules (one sentence each):
  clean_labels_v7        - adapt stroke neighbor dominance (0.45 vs 0.78) based on dark/neutral keyline presence.
  grow_layers_v7         - prioritize frontmost depth^2.2 and push top-border skies to back sheets while staying 1-piece.
  select_auto_bondings_v7- use 2mm foam dots, 50% area overlap, and p98<=28mm/max<=36mm for dense pegboard sheets.
  compute_depth_spearman_r- measure rank correlation between Depth-Anything-V2 and frontmost visible sheet index.
  paint_stack_v7         - end-to-end Round 23 extractor with Ornate v3 option.
"""

import sys

import cv2
import numpy as np
from scipy import ndimage, stats


from .cardstock_r13_core import _zhang_suen_thinning as _thin, true_lab_to_rgb_hex  # noqa: E402
from .geom_ops import _geodesic_bfs_dist_mm  # noqa: E402
from .stack_painter import (  # noqa: E402
    _disk,
    _regions,
    build_sheets,
    detect_carrier,
    flatten_and_quantize,
    merge_thin_layers,
)
from .stack_painter_v5 import detect_subkerf_text  # noqa: E402
from .stack_painter_v6 import attach_pen_text_to_host_v6  # noqa: E402


def clean_labels_v7(labels, ppm, centers, text_boxes=None, min_area_mm2=1.5, min_width_mm=0.80,
                    stroke_min_len_mm=2.2, stroke_min_dE=20.0):
    """Absorb sub-kerf text & dark/neutral keylines; adapt stroke preservation when no keylines exist."""
    H, W = labels.shape
    lab = labels.copy()
    # On photo landscapes (signaled by min_area_mm2 >= 5.0 for stack_painter_v8's is_photo_landscape flag),
    # keep cuttable architectural, foliage-spire, and dock/canoe features down to ~2.0 mm^2 during painting
    # instead of bluntly erasing whole gabled roofs, pine tips, and wooden docks/canoes before mat-peel hardening!
    eff_min_area_mm2 = min(float(min_area_mm2), 2.0) if float(min_area_mm2) >= 5.0 else float(min_area_mm2)
    a_px = eff_min_area_mm2 * ppm * ppm
    r_s = max(1, int(np.ceil(0.5 * min_width_mm * ppm)))
    r_open = max(1, int(round(0.5 * min_width_mm * ppm)))
    k_w = _disk(r_open)
    k_tip = _disk(max(1, r_open - 1))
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

    eff_dom_frac = 0.78 if keyline_cols else 0.45
    eff_min_dE = stroke_min_dE if keyline_cols else 18.0

    unknown = np.zeros(lab.shape, dtype=bool)
    text_box_mask = np.zeros(lab.shape, dtype=bool)
    if text_boxes:
        for tb in text_boxes:
            x1, y1, x2, y2 = tb["bbox_px"]
            y1c, y2c = max(0, y1 - 2), min(H, y2 + 2)
            x1c, x2c = max(0, x1 - 2), min(W, x2 + 2)
            sub_fg = cv2.dilate(tb["fg_mask"][y1c:y2c, x1c:x2c].astype(np.uint8), k3).astype(bool)
            unknown[y1c:y2c, x1c:x2c] |= sub_fg
            text_box_mask[max(0, y1 - 4):min(H, y2 + 4), max(0, x1 - 4):min(W, x2 + 4)] = True

    strokes = []
    focal_dots = []
    eye_collars = []
    if centers is not None:
        # Preserve peel-safe compact high-contrast dark facial dots (e.g. BOTH calico cat eyes sitting on white/cream or warm orange calico head)
        bright_cols = [idx for idx, ctr in enumerate(centers) if float(ctr[0]) > 42.0]
        dark_cols = [idx for idx, ctr in enumerate(centers) if float(ctr[0]) < 34.0]
        if bright_cols and dark_cols:
            bright_mask = np.isin(lab, bright_cols) & (~unknown)
            bright_filled = ndimage.binary_fill_holes(bright_mask)
            # Preserve clean compact oval dark eyes inside bright faces (rx~0.55mm, ry~0.68mm -> ~1.10x1.36mm raw,
            # ~0.90x1.20mm post-buffer SVG, area ~0.85mm^2 >= 0.50mm^2): sleek & proportional (NOT giant 1.40mm holes!)
            # while surviving svg_drag_blade_hardener (>=1.2mm / >=0.50mm^2) with a wide >=1.3mm bridge between eyes!
            bright_edt_mm = cv2.distanceTransform(bright_filled.astype(np.uint8), cv2.DIST_L2, 5) / max(float(ppm), 1e-6)
            rx_eye_px = max(2.65, min(2.90, 0.55 * float(ppm)))
            ry_eye_px = max(3.35, min(3.60, 0.68 * float(ppm)))
            r_eye_ceil = int(np.ceil(max(rx_eye_px, ry_eye_px))) + 1
            min_sep_px = max(3.2, 0.62 * float(ppm))
            kept_centers = []
            eye_meta = []
            for dc in dark_cols:
                dm = (lab == dc) & (~unknown)
                if not dm.any():
                    continue
                nd_cc, cc_d, st_d, ctr_d = cv2.connectedComponentsWithStats(dm.astype(np.uint8), connectivity=8)
                for lbl_d in range(1, nd_cc):
                    a_d = int(st_d[lbl_d, cv2.CC_STAT_AREA])
                    a_mm2 = float(a_d) / max(float(ppm * ppm), 1e-6)
                    if a_mm2 < 0.12 or a_mm2 > 1.8:
                        continue
                    w_d, h_d = int(st_d[lbl_d, cv2.CC_STAT_WIDTH]), int(st_d[lbl_d, cv2.CC_STAT_HEIGHT])
                    if max(w_d, h_d) > max(4, 2.4 * min(max(w_d, 1), max(h_d, 1))):
                        continue
                    cx_f, cy_f = float(ctr_d[lbl_d][0]), float(ctr_d[lbl_d][1])
                    cx_i, cy_i = int(round(cx_f)), int(round(cy_f))
                    if not (0 <= cy_i < H and 0 <= cx_i < W):
                        continue
                    if float(bright_edt_mm[cy_i, cx_i]) < 0.45:
                        continue
                    x0d, y0d = int(st_d[lbl_d, 0]), int(st_d[lbl_d, 1])
                    y1d, y2d = max(0, y0d - 2), min(H, y0d + h_d + 2)
                    x1d, x2d = max(0, x0d - 2), min(W, x0d + w_d + 2)
                    sub_d = cc_d[y1d:y2d, x1d:x2d] == lbl_d
                    ring_d = (cv2.dilate(sub_d.astype(np.uint8), k3) > 0) & (~sub_d)
                    if not ring_d.any():
                        continue
                    nb_vals = lab[y1d:y2d, x1d:x2d][ring_d]
                    bright_frac = float(np.isin(nb_vals, bright_cols).mean())
                    if bright_frac < 0.55:
                        continue
                    nb_dom = int(np.bincount(nb_vals[nb_vals >= 0]).argmax())
                    if float(np.linalg.norm(centers[dc] - centers[nb_dom])) < 28.0:
                        continue
                    if any(np.hypot(cx_f - kx, cy_f - ky) < (2.0 * rx_eye_px + min_sep_px) for kx, ky in kept_centers):
                        continue
                    yb0, yb1 = max(0, cy_i - r_eye_ceil), min(H, cy_i + r_eye_ceil + 1)
                    xb0, xb1 = max(0, cx_i - r_eye_ceil), min(W, cx_i + r_eye_ceil + 1)
                    yy_e, xx_e = np.ogrid[yb0:yb1, xb0:xb1]
                    sub_disk = (((xx_e - cx_f) / rx_eye_px) ** 2 + ((yy_e - cy_f) / ry_eye_px) ** 2) <= 1.0
                    if not sub_disk.any():
                        continue
                    dot_m = np.zeros((H, W), dtype=bool)
                    dot_m[yb0:yb1, xb0:xb1] = sub_disk
                    # Verify clean oval eye stays comfortably inside the head region
                    if float(bright_edt_mm[dot_m].min()) >= 0.08:
                        focal_dots.append((int(dc), dot_m))
                        kept_centers.append((cx_f, cy_f))
                        eye_meta.append((cx_f, cy_f, nb_vals.copy()))

            # Symmetric face-eye framing: when two horizontal eyes form a face pair and one sits fully inside a bright
            # neutral face (Cream Parchment) while its symmetric sibling sits right on the edge of a warm calico patch,
            # wrap the sibling eye with a peel-safe ~1.15mm neutral face rim (clamped inside the head) so BOTH eyes
            # read symmetrically 1 layer above Dark Chocolate without a 3-layer drop-shadow cliff swallowing one eye!
            if len(eye_meta) >= 2:
                neutral_face_cols = [
                    idx for idx, ctr in enumerate(centers)
                    if float(ctr[0]) >= 82.0 and float(np.hypot(float(ctr[1]), float(ctr[2]))) <= 20.0
                ]
                if neutral_face_cols:
                    for idx_a in range(len(eye_meta)):
                        cxa, cya, nba = eye_meta[idx_a]
                        fa_hits = nba[np.isin(nba, neutral_face_cols)]
                        if fa_hits.size < int(0.75 * max(nba.size, 1)):
                            continue
                        c_face = int(np.bincount(fa_hits).argmax())
                        for idx_b in range(len(eye_meta)):
                            if idx_b == idx_a:
                                continue
                            cxb, cyb, nbb = eye_meta[idx_b]
                            if abs(cya - cyb) > 1.2 * float(ppm):
                                continue
                            sep_x = abs(cxa - cxb)
                            if not (1.5 * float(ppm) <= sep_x <= 5.5 * float(ppm)):
                                continue
                            fb_frac = float((nbb == c_face).mean()) if nbb.size > 0 else 0.0
                            if fb_frac >= 0.80:
                                continue
                            # Check that the sibling eye borders warm midtone fur (L* in [42..80], b* >= 12)
                            warm_fur_nb = [
                                int(v) for v in nbb
                                if 0 <= int(v) < len(centers)
                                and int(v) != c_face
                                and 42.0 <= float(centers[int(v)][0]) <= 80.0
                                and float(centers[int(v)][2]) >= 12.0
                            ]
                            if not warm_fur_nb:
                                continue
                            rim_px = 1.15 * float(ppm)
                            rx_col = rx_eye_px + rim_px
                            ry_col = ry_eye_px + rim_px
                            r_col_ceil = int(np.ceil(max(rx_col, ry_col))) + 1
                            cxi_b, cyi_b = int(round(cxb)), int(round(cyb))
                            yc0, yc1 = max(0, cyi_b - r_col_ceil), min(H, cyi_b + r_col_ceil + 1)
                            xc0, xc1 = max(0, cxi_b - r_col_ceil), min(W, cxi_b + r_col_ceil + 1)
                            yy_c, xx_c = np.ogrid[yc0:yc1, xc0:xc1]
                            col_ell = (((xx_c - cxb) / rx_col) ** 2 + ((yy_c - cyb) / ry_col) ** 2) <= 1.0
                            col_m = np.zeros((H, W), dtype=bool)
                            # Keep collar strictly inside the head region (bright_filled) and away from bright window glow
                            head_ok = bright_filled & (~np.isin(lab, [
                                idx for idx, ctr in enumerate(centers)
                                if float(ctr[0]) >= 74.0 and float(ctr[2]) >= 34.0
                            ]))
                            col_m[yc0:yc1, xc0:xc1] = col_ell & head_ok[yc0:yc1, xc0:xc1]
                            if col_m.any():
                                eye_collars.append((c_face, col_m))

    if centers is not None and float(min_area_mm2) < 5.0:
        # Principle #1 & #2 (Closed Foreground Subject Silhouettes + Dark/Warm Vessel-Plume Barrier Protection):
        # 1) Complete compact bright neutral foreground subjects (e.g. sitting calico cat) by absorbing bounded
        #    warm surface markings (right ear, concave torso patches, curved tail stripes) with no dark barrier.
        # 2) Absorb sub-cuttable (<1.6mm) vivid decorative bands sandwiched inside compact bright ceramic vessels
        #    (e.g. thin curved red bowl stripe) so the semicircular bowl body never collapses into a crescent.
        # 3) Record distinct pre-cleaning bright components (e.g. ceramic bowl vs rising steam wisps) and any
        #    intervening dark/warm barrier between them so MORPH_OPEN & unknown-fill NEVER weld plumes onto vessels!
        ppm2_pre = max(float(ppm * ppm), 1e-6)
        dark_cols_pre = [idx for idx, ctr in enumerate(centers) if float(ctr[0]) < 34.0]
        warm_mark_cols = [
            idx for idx, ctr in enumerate(centers)
            if 42.0 <= float(ctr[0]) <= 80.0 and float(ctr[2]) >= 10.0 and float(ctr[1]) <= 32.0
        ]
        vivid_band_cols = [
            idx for idx, ctr in enumerate(centers)
            if float(ctr[1]) > 30.0 and float(np.hypot(float(ctr[1]), float(ctr[2]))) > 38.0
        ]
        bright_neu_cols = [
            idx for idx, ctr in enumerate(centers)
            if float(ctr[0]) >= 82.0 and float(np.hypot(float(ctr[1]), float(ctr[2]))) <= 20.0
        ]
        if bright_neu_cols:
            for c_bn in bright_neu_cols:
                m_bn = (lab == c_bn) & (~unknown) & (~text_box_mask)
                if not m_bn.any():
                    continue
                nbn, cc_bn, st_bn, _ = cv2.connectedComponentsWithStats(m_bn.astype(np.uint8), connectivity=8)
                # Identify compact non-border interior bright components (<=450 mm^2)
                compact_bn_ids = []
                big_subj_ids = []
                for lb_i in range(1, nbn):
                    a_b = float(st_bn[lb_i, cv2.CC_STAT_AREA]) / ppm2_pre
                    xb, yb, wb, hb = int(st_bn[lb_i, 0]), int(st_bn[lb_i, 1]), int(st_bn[lb_i, 2]), int(st_bn[lb_i, 3])
                    touches_edge = (xb <= 1 or yb <= 1 or xb + wb >= W - 1 or yb + hb >= H - 1)
                    if (not touches_edge) and 0.8 <= a_b <= 450.0:
                        compact_bn_ids.append(lb_i)
                        if a_b >= 40.0 and float(hb) >= 0.85 * float(max(wb, 1)):
                            big_subj_ids.append(lb_i)
                if not compact_bn_ids:
                    continue
                compact_bn_mask = np.isin(cc_bn, compact_bn_ids)
                big_subj_mask = np.isin(cc_bn, big_subj_ids) if big_subj_ids else np.zeros((H, W), dtype=bool)
                # (1a) Absorb isolated warm surface markings (right ear, flank spots, curved tail stripes)
                if warm_mark_cols:
                    for c_wm in warm_mark_cols:
                        m_wm = (lab == c_wm) & (~unknown) & (~text_box_mask)
                        if not m_wm.any():
                            continue
                        nwm, cc_wm, st_wm, _ = cv2.connectedComponentsWithStats(m_wm.astype(np.uint8), connectivity=8)
                        for lw_i in range(1, nwm):
                            a_w = float(st_wm[lw_i, cv2.CC_STAT_AREA]) / ppm2_pre
                            if a_w < 0.4 or a_w > 12.0:
                                continue
                            xw, yw, ww, hw = int(st_wm[lw_i, 0]), int(st_wm[lw_i, 1]), int(st_wm[lw_i, 2]), int(st_wm[lw_i, 3])
                            if xw <= 1 or yw <= 1 or xw + ww >= W - 1 or yw + hw >= H - 1:
                                continue
                            y1w, y2w = max(0, yw - 2), min(H, yw + hw + 2)
                            x1w, x2w = max(0, xw - 2), min(W, xw + ww + 2)
                            sub_w = cc_wm[y1w:y2w, x1w:x2w] == lw_i
                            ring_w = (cv2.dilate(sub_w.astype(np.uint8), k3) > 0) & (~sub_w)
                            r_tot = int(ring_w.sum())
                            if r_tot == 0:
                                continue
                            touched_bn = set(int(v) for v in np.unique(cc_bn[y1w:y2w, x1w:x2w][ring_w]) if int(v) in compact_bn_ids)
                            if not touched_bn:
                                continue
                            # Case 1: Narrow curved stripe bridging >=2 compact bright pieces (e.g. striped cat tail)
                            is_tail_stripe = (
                                a_w <= 5.0
                                and len(touched_bn) >= 2
                                and any(float(st_bn[tid, cv2.CC_STAT_AREA]) / ppm2_pre <= 15.0 for tid in touched_bn)
                            )
                            # Case 2: Bounded warm surface marking hugging a seated vertical bright subject (e.g. calico ear/flank)
                            is_subj_patch = False
                            if big_subj_ids:
                                ring_w2 = (cv2.dilate(sub_w.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~sub_w)
                                touched_big = set(int(v) for v in np.unique(cc_bn[y1w:y2w, x1w:x2w][ring_w2]) if int(v) in big_subj_ids)
                                if touched_big:
                                    t_subj = int((ring_w2 & big_subj_mask[y1w:y2w, x1w:x2w]).sum())
                                    r_tot2 = max(1, int(ring_w2.sum()))
                                    subj_tid = next(iter(touched_big))
                                    subj_y1 = int(st_bn[subj_tid, 1])
                                    subj_y2 = int(st_bn[subj_tid, 1] + st_bn[subj_tid, 3])
                                    # Must hug subject along >=14% of dilated ring and sit above subject's base (no counter bleed!)
                                    if (
                                        float(t_subj) / float(r_tot2) >= 0.14
                                        and (yw + 0.5 * hw) <= float(subj_y2) - 0.12 * float(max(subj_y2 - subj_y1, 1))
                                        and yw >= subj_y1 - int(round(1.5 * float(ppm)))
                                    ):
                                        is_subj_patch = True
                            if is_tail_stripe or is_subj_patch:
                                lab[y1w:y2w, x1w:x2w][sub_w] = c_bn
                # (1b) Fill C-shaped warm torso notches strictly inside morphological closing of seated bright subjects
                # (clamped to upper 82% of subject height so open counter arches tucked under curved tails stay open!)
                if big_subj_ids and warm_mark_cols:
                    m_bn2 = (lab == c_bn) & (~unknown) & (~text_box_mask)
                    nbn2, cc_bn2, st_bn2, _ = cv2.connectedComponentsWithStats(m_bn2.astype(np.uint8), connectivity=8)
                    r_cl_subj = max(3, int(round(2.4 * float(ppm))))
                    k_cl_subj = _disk(r_cl_subj)
                    warm_all_m = np.isin(lab, warm_mark_cols) & (~unknown) & (~text_box_mask)
                    for lb2 in range(1, nbn2):
                        a_b2 = float(st_bn2[lb2, cv2.CC_STAT_AREA]) / ppm2_pre
                        xb2, yb2, wb2, hb2 = int(st_bn2[lb2, 0]), int(st_bn2[lb2, 1]), int(st_bn2[lb2, 2]), int(st_bn2[lb2, 3])
                        if xb2 <= 1 or yb2 <= 1 or xb2 + wb2 >= W - 1 or yb2 + hb2 >= H - 1:
                            continue
                        if not (40.0 <= a_b2 <= 450.0 and float(hb2) >= 0.85 * float(max(wb2, 1))):
                            continue
                        pad_c = r_cl_subj + 2
                        yc0, yc1 = max(0, yb2 - pad_c), min(H, yb2 + hb2 + pad_c)
                        xc0, xc1 = max(0, xb2 - pad_c), min(W, xb2 + wb2 + pad_c)
                        sub_s = cc_bn2[yc0:yc1, xc0:xc1] == lb2
                        sub_cl = cv2.morphologyEx(sub_s.astype(np.uint8), cv2.MORPH_CLOSE, k_cl_subj) > 0
                        notch_m = sub_cl & (~sub_s) & warm_all_m[yc0:yc1, xc0:xc1]
                        # Clamp torso notch fill strictly above the lower 20% tail-arch zone
                        y_torso_cut = max(0, int(round((yb2 + 0.80 * hb2) - yc0)))
                        if y_torso_cut < notch_m.shape[0]:
                            notch_m[y_torso_cut:, :] = False
                        if notch_m.any():
                            # Only absorb compact warm notches (<= 10 mm^2 each), never background shelves!
                            nn_m, ccn_m, stn_m, _ = cv2.connectedComponentsWithStats(notch_m.astype(np.uint8), connectivity=8)
                            for lnm in range(1, nn_m):
                                if float(stn_m[lnm, cv2.CC_STAT_AREA]) / ppm2_pre <= 10.0:
                                    lab[yc0:yc1, xc0:xc1][ccn_m == lnm] = c_bn
                # (1c) Absorb sub-cuttable curved vivid decorative rim stripes (<=6.0 mm^2, <=1.6 mm thick)
                # sandwiched inside compact bright ceramic vessels (keeps semicircular bowl solid & unbroken!)
                if vivid_band_cols:
                    m_bn3 = (lab == c_bn) & (~unknown) & (~text_box_mask)
                    for c_vb in vivid_band_cols:
                        m_vb = (lab == c_vb) & (~unknown) & (~text_box_mask)
                        if not m_vb.any():
                            continue
                        nvb, cc_vb, st_vb, _ = cv2.connectedComponentsWithStats(m_vb.astype(np.uint8), connectivity=8)
                        for lvb in range(1, nvb):
                            a_v = float(st_vb[lvb, cv2.CC_STAT_AREA]) / ppm2_pre
                            xv, yv, wv, hv = int(st_vb[lvb, 0]), int(st_vb[lvb, 1]), int(st_vb[lvb, 2]), int(st_vb[lvb, 3])
                            if a_v < 0.5 or a_v > 6.0 or wv < int(round(2.5 * max(hv, 1))):
                                continue
                            y1v, y2v = max(0, yv - 2), min(H, yv + hv + 2)
                            x1v, x2v = max(0, xv - 2), min(W, xv + wv + 2)
                            sub_v = cc_vb[y1v:y2v, x1v:x2v] == lvb
                            dt_v = cv2.distanceTransform(sub_v.astype(np.uint8), cv2.DIST_L2, 5)
                            if 2.0 * float(dt_v.max()) / max(float(ppm), 1e-6) > 1.65:
                                continue
                            ring_v = (cv2.dilate(sub_v.astype(np.uint8), k3) > 0) & (~sub_v)
                            if ring_v.any() and float((ring_v & m_bn3[y1v:y2v, x1v:x2v]).sum()) / float(ring_v.sum()) >= 0.55:
                                lab[y1v:y2v, x1v:x2v][sub_v] = c_bn

        # Pre-MORPH_OPEN inner-pocket merge: absorb tiny (<=2.0 mm^2) non-dark, moderate-contrast interior pockets
        # (e.g. 33px Terracotta inner cat ear inside Amber Ochre outer ear) AND tiny (<=1.2 mm^2) low-chroma shading
        # specks (e.g. Warm Taupe whisker/paw-crease AA lines inside Cream Parchment cat body) BEFORE MORPH_OPEN
        # so MORPH_OPEN never amputates pointed ear tips or chews jagged notches into seated cat paws/cheeks!
        max_inner_pkt_px = max(12, int(round(2.0 * ppm * ppm)))
        max_neutral_speck_px = max(8, int(round(1.2 * ppm * ppm)))
        dark_dot_guard = np.zeros((H, W), dtype=bool)
        for _, dm_g in focal_dots:
            dark_dot_guard |= dm_g
        for c_pk in np.unique(lab):
            c_pki = int(c_pk)
            if c_pki < 0 or float(centers[c_pki][0]) < 34.0:
                continue
            m_pk = (lab == c_pki) & (~unknown)
            if not m_pk.any():
                continue
            pk_l = float(centers[c_pki][0])
            pk_ch = float(np.hypot(float(centers[c_pki][1]), float(centers[c_pki][2])))
            npk, cc_pk, st_pk, _ = cv2.connectedComponentsWithStats(m_pk.astype(np.uint8), connectivity=8)
            for lbl_pk in range(1, npk):
                a_pk = int(st_pk[lbl_pk, cv2.CC_STAT_AREA])
                if a_pk < 4 or a_pk > max_inner_pkt_px:
                    continue
                x0p, y0p, w0p, h0p = int(st_pk[lbl_pk, 0]), int(st_pk[lbl_pk, 1]), int(st_pk[lbl_pk, 2]), int(st_pk[lbl_pk, 3])
                y1p, y2p = max(0, y0p - 2), min(H, y0p + h0p + 2)
                x1p, x2p = max(0, x0p - 2), min(W, x0p + w0p + 2)
                sub_pk = cc_pk[y1p:y2p, x1p:x2p] == lbl_pk
                ring_pk = (cv2.dilate(sub_pk.astype(np.uint8), k3) > 0) & (~sub_pk)
                nb_pk = lab[y1p:y2p, x1p:x2p][ring_pk]
                nb_pk = nb_pk[(nb_pk >= 0) & (nb_pk != c_pki)]
                if nb_pk.size == 0:
                    continue
                bc_pk = np.bincount(nb_pk)
                enc_c = int(bc_pk.argmax())
                enc_frac = float(bc_pk[enc_c]) / float(nb_pk.size)
                de_pk = float(np.linalg.norm(centers[c_pki] - centers[enc_c]))
                enc_is_bright_neutral = (
                    float(centers[enc_c][0]) >= 82.0
                    and float(np.hypot(float(centers[enc_c][1]), float(centers[enc_c][2]))) <= 20.0
                )
                is_moderate_pocket = enc_frac >= 0.72 and de_pk <= 28.0
                is_neutral_crease_speck = (
                    a_pk <= max_neutral_speck_px
                    and enc_is_bright_neutral
                    and pk_l >= 38.0
                    and pk_ch <= 18.0
                    and enc_frac >= 0.62
                    and de_pk <= 40.0
                )
                if is_moderate_pocket or is_neutral_crease_speck:
                    lab[y1p:y2p, x1p:x2p][sub_pk] = enc_c

        # Pre-MORPH_OPEN topological hole-fill for tiny non-dark multi-color pockets (<= 2.2 mm^2) enclosed inside
        # bright or vivid foreground contours (e.g. pink+amber inner triangle enclosed inside white pointed left cat ear!):
        # excludes dull neutral AA rings (e.g. Warm Taupe around text letters) and text_box_mask!
        dark_mask_all = np.isin(lab, [idx for idx, ctr in enumerate(centers) if float(ctr[0]) < 34.0]) | dark_dot_guard
        max_topo_pkt_px = max(14, int(round(2.2 * ppm * ppm)))
        for c_enc in np.unique(lab):
            c_ei = int(c_enc)
            if c_ei < 0:
                continue
            ce_l = float(centers[c_ei][0])
            ce_ch = float(np.hypot(float(centers[c_ei][1]), float(centers[c_ei][2])))
            if ce_l < 75.0 and ce_ch < 24.0:
                continue
            m_enc = (lab == c_ei) & (~unknown) & (~text_box_mask)
            if not m_enc.any():
                continue
            holes_enc = ndimage.binary_fill_holes(m_enc) & (~m_enc) & (~unknown) & (~text_box_mask)
            if not holes_enc.any():
                continue
            nh_e, cch_e, sth_e, _ = cv2.connectedComponentsWithStats(holes_enc.astype(np.uint8), connectivity=8)
            for lbl_he in range(1, nh_e):
                ah_e = int(sth_e[lbl_he, cv2.CC_STAT_AREA])
                if ah_e < 2 or ah_e > max_topo_pkt_px:
                    continue
                h_m = cch_e == lbl_he
                if (h_m & dark_mask_all).any() or (h_m & text_box_mask).any():
                    continue
                lab[h_m] = c_ei

    # Snapshot pre-MORPH_OPEN bright neutral components & intervening dark/warm barriers (e.g. horizontal dark window
    # sill + golden broth separating a ceramic ramen bowl below from rising white steam wisps above!) so MORPH_OPEN
    # and unknown-fill NEVER weld plumes onto vessels across a dark/warm contour barrier!
    pre_barrier_mask = np.zeros((H, W), dtype=bool)
    bright_neu_all = []
    if centers is not None and float(min_area_mm2) < 5.0:
        bright_neu_all = [
            idx for idx, ctr in enumerate(centers)
            if float(ctr[0]) >= 82.0 and float(np.hypot(float(ctr[1]), float(ctr[2]))) <= 20.0
        ]
        dark_or_broth_cols = [
            idx for idx, ctr in enumerate(centers)
            if float(ctr[0]) < 36.0 or (float(ctr[0]) >= 55.0 and float(ctr[2]) >= 28.0)
        ]
        if bright_neu_all and dark_or_broth_cols:
            m_bpre = np.isin(lab, bright_neu_all) & (~unknown) & (~text_box_mask)
            if m_bpre.any():
                nbp, cc_bp, st_bp, _ = cv2.connectedComponentsWithStats(m_bpre.astype(np.uint8), connectivity=8)
                if nbp >= 3:
                    # Dilate each compact bright component (<=450 mm^2) by ~2.4mm; where >=2 distinct bright CCs'
                    # neighborhoods overlap on an original dark/broth pixel, mark it as a protected barrier!
                    ppm2_bp = max(float(ppm * ppm), 1e-6)
                    r_bar = max(4, int(round(2.4 * float(ppm))))
                    k_bar = _disk(r_bar)
                    hit_cnt = np.zeros((H, W), dtype=np.uint8)
                    for lbp in range(1, nbp):
                        a_bp = float(st_bp[lbp, cv2.CC_STAT_AREA]) / ppm2_bp
                        if a_bp < 2.5 or a_bp > 450.0:
                            continue
                        xbp, ybp, wbp, hbp = int(st_bp[lbp, 0]), int(st_bp[lbp, 1]), int(st_bp[lbp, 2]), int(st_bp[lbp, 3])
                        yp0, yp1 = max(0, ybp - r_bar - 1), min(H, ybp + hbp + r_bar + 1)
                        xp0, xp1 = max(0, xbp - r_bar - 1), min(W, xbp + wbp + r_bar + 1)
                        dil_c = cv2.dilate((cc_bp[yp0:yp1, xp0:xp1] == lbp).astype(np.uint8), k_bar) > 0
                        hit_cnt[yp0:yp1, xp0:xp1] += dil_c.astype(np.uint8)
                    pre_barrier_mask = (hit_cnt >= 2) & (~m_bpre) & np.isin(lab, dark_or_broth_cols) & (~text_box_mask)
                    # Also rescue thin dark structural barriers inside pre_barrier_mask directly into strokes!
                    dark_bar = pre_barrier_mask & np.isin(
                        lab, [idx for idx, ctr in enumerate(centers) if float(ctr[0]) < 36.0]
                    )
                    if dark_bar.any():
                        for d_bc in np.unique(lab[dark_bar]):
                            d_bci = int(d_bc)
                            if d_bci >= 0:
                                sm_bar = cv2.dilate((dark_bar & (lab == d_bci)).astype(np.uint8), _disk(max(1, int(round(0.35 * min_width_mm * ppm))))) > 0
                                strokes.append((d_bci, sm_bar & (~m_bpre)))
    for c in np.unique(lab):
        c_int = int(c)
        m = lab == c_int
        opened = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k_w).astype(bool)
        # Corner/tip-preserving restoration: preserve crisp protruding pointed tips strictly on bright neutral
        # foreground ears/crowns (L* >= 75, e.g. calico cat pointed white left ear) or near-black conifer spires
        # (L* < 20) attached to a surviving opened body with high contrast (dE >= 26) — NEVER altering midtone
        # roof-tile weaves or dark-chocolate architectural grids!
        c_tip_l = float(centers[c_int][0]) if (centers is not None and 0 <= c_int < len(centers)) else 50.0
        if centers is not None and r_open >= 2 and c_int not in keyline_cols and opened.any() and (c_tip_l >= 75.0 or c_tip_l < 20.0):
            opened_tip = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k_tip).astype(bool)
            tip_cand = opened_tip & (~opened) & (~unknown) & (~text_box_mask)
            if tip_cand.any():
                is_dark_spire = c_tip_l < 20.0
                min_tip_px = max(10, int(round(0.40 * ppm * ppm)))
                max_tip_px = max(14, int(round((14.0 if is_dark_spire else 3.2) * ppm * ppm)))
                max_aspect_t = 5.5 if is_dark_spire else 3.5
                min_de_t = 11.5 if is_dark_spire else 26.0
                op_dil = cv2.dilate(opened.astype(np.uint8), k3) > 0
                nt_c, cct_c, stt_c, _ = cv2.connectedComponentsWithStats(tip_cand.astype(np.uint8), connectivity=8)
                for lbl_t in range(1, nt_c):
                    a_t = int(stt_c[lbl_t, cv2.CC_STAT_AREA])
                    if a_t < min_tip_px or a_t > max_tip_px:
                        continue
                    x0t, y0t, w0t, h0t = int(stt_c[lbl_t, 0]), int(stt_c[lbl_t, 1]), int(stt_c[lbl_t, 2]), int(stt_c[lbl_t, 3])
                    if min(w0t, h0t) < 3 or max(w0t, h0t) > max_aspect_t * min(w0t, h0t):
                        continue
                    y1t, y2t = max(0, y0t - 2), min(H, y0t + h0t + 2)
                    x1t, x2t = max(0, x0t - 2), min(W, x0t + w0t + 2)
                    sub_t = cct_c[y1t:y2t, x1t:x2t] == lbl_t
                    if (sub_t & text_box_mask[y1t:y2t, x1t:x2t]).any():
                        continue
                    if not (sub_t & op_dil[y1t:y2t, x1t:x2t]).any():
                        continue
                    all_ring = (cv2.dilate(sub_t.astype(np.uint8), k3) > 0) & (~sub_t)
                    ext_ring = all_ring & (~m[y1t:y2t, x1t:x2t])
                    # True pointed tips protrude outward (majority of perimeter touches exterior background, NOT flat seam!)
                    if int(all_ring.sum()) == 0 or float(ext_ring.sum()) / float(all_ring.sum()) < (0.48 if is_dark_spire else 0.55):
                        continue
                    nb_t = lab[y1t:y2t, x1t:x2t][ext_ring]
                    nb_t = nb_t[(nb_t >= 0) & (nb_t != c_int)]
                    if nb_t.size == 0:
                        continue
                    nb_dom_t = int(np.bincount(nb_t).argmax())
                    if float(np.linalg.norm(centers[c_int] - centers[nb_dom_t])) >= min_de_t:
                        opened[y1t:y2t, x1t:x2t] |= sub_t
            # Also preserve slender curved bright appendages & vertical rising plumes (e.g. cat's curved tail tip,
            # thin rising steam wisps >= 2.8 mm^2, h >= 1.5*w) using gentler k_tip so MORPH_OPEN never amputates them!
            if float(min_area_mm2) < 5.0 and c_int in bright_neu_all:
                opened_slender = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, k_tip).astype(bool) & (~unknown) & (~text_box_mask) & (~pre_barrier_mask)
                slender_gain = opened_slender & (~opened)
                if slender_gain.any():
                    ns_g, ccs_g, sts_g, _ = cv2.connectedComponentsWithStats(opened_slender.astype(np.uint8), connectivity=8)
                    ppm2_sg = max(float(ppm * ppm), 1e-6)
                    for lbs_g in range(1, ns_g):
                        a_sg = float(sts_g[lbs_g, cv2.CC_STAT_AREA]) / ppm2_sg
                        ws_g, hs_g = int(sts_g[lbs_g, 2]), int(sts_g[lbs_g, 3])
                        if 2.8 <= a_sg <= 16.0 and float(hs_g) >= 1.4 * float(max(ws_g, 1)):
                            comp_sg = ccs_g == lbs_g
                            if (comp_sg & slender_gain).any():
                                opened |= comp_sg
                    # Also restore slender curved tail-like extensions (>=1.5 mm^2, <=8.0 mm^2) directly attached to a bright body
                    op_dil2 = cv2.dilate(opened.astype(np.uint8), k3) > 0
                    nt_g, cct_g, stt_g, _ = cv2.connectedComponentsWithStats(slender_gain.astype(np.uint8), connectivity=8)
                    for lbt_g in range(1, nt_g):
                        a_tg = float(stt_g[lbt_g, cv2.CC_STAT_AREA]) / ppm2_sg
                        if 1.2 <= a_tg <= 8.0:
                            comp_tg = cct_g == lbt_g
                            if (comp_tg & op_dil2).any():
                                opened |= comp_tg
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
                # Rescue short dark/high-contrast bridge necks where MORPH_OPEN broke a continuous outline loop (e.g. helmet chin rim)
                is_loop_bridge = False
                if centers is not None and float(centers[c_int][0]) < 45.0 and int(st_s[i, cv2.CC_STAT_AREA]) >= 2:
                    yb1, yb2 = max(0, y0 - 5), min(H, y0 + h0 + 5)
                    xb1, xb2 = max(0, x0 - 5), min(W, x0 + w0 + 5)
                    op_win = opened[yb1:yb2, xb1:xb2]
                    sl_win = cc_s[yb1:yb2, xb1:xb2] == i
                    n_op_before = int(cv2.connectedComponents(op_win.astype(np.uint8), connectivity=8)[0]) - 1
                    if n_op_before >= 2:
                        n_op_after = int(cv2.connectedComponents((op_win | sl_win).astype(np.uint8), connectivity=8)[0]) - 1
                        if n_op_after < n_op_before:
                            is_loop_bridge = True
                if is_loop_bridge:
                    sm_full = np.zeros_like(sliver)
                    seed_b = sk_c if sk_c.any() else comp_c
                    sm_full[y1:y2, x1:x2] = cv2.dilate(seed_b.astype(np.uint8), _disk(r_s)).astype(bool)
                    strokes.append((c_int, sm_full))
                    sliver[y1:y2, x1:x2] &= ~comp_c
                    continue
                if sk_c.sum() / ppm < stroke_min_len_mm:
                    continue
                nb = lab[y1:y2, x1:x2][ring_src[y1:y2, x1:x2]]
                nb = nb[(nb >= 0) & (~np.isin(nb, list(keyline_cols)))] if keyline_cols else nb[nb >= 0]
                if nb.size == 0:
                    continue
                bc = np.bincount(nb)
                nbc = int(bc.argmax())
                dom_frac = float(bc[nbc]) / float(nb.size)
                # Reject 1-px anti-aliasing transition seams sitting halfway between two neighboring colors
                is_aa_seam = False
                if dom_frac < 0.72 and len(bc) > 1:
                    bc_tmp = bc.copy()
                    bc_tmp[nbc] = 0
                    nbc2 = int(bc_tmp.argmax())
                    if bc_tmp[nbc2] > 0 and float(bc_tmp[nbc2]) / float(nb.size) >= 0.18 and float(bc[nbc] + bc_tmp[nbc2]) / float(nb.size) >= 0.74:
                        p1, p2, pc = centers[nbc], centers[nbc2], centers[c_int]
                        v = p2 - p1
                        v2 = float(np.dot(v, v))
                        if v2 > 1e-4:
                            t_proj = float(np.dot(pc - p1, v)) / v2
                            proj = p1 + np.clip(t_proj, 0.0, 1.0) * v
                            if 0.12 <= t_proj <= 0.88 and float(np.linalg.norm(pc - proj)) <= 14.0:
                                is_aa_seam = True
                if (not is_aa_seam) and dom_frac >= eff_dom_frac and np.linalg.norm(centers[c_int] - centers[nbc]) >= eff_min_dE:
                    # Preserve dark structural outlines & rhythmic vertical noren curtain panel slits over bright white cloth;
                    # reject low-contrast warm/taupe AA specks AND avoid stroke-dilating thin white steam ribbons over warm
                    # glowing backgrounds (which welds floating steam onto the ramen bowl into a white fishhook!).
                    nbc_l, nbc_a, nbc_b = float(centers[nbc][0]), float(centers[nbc][1]), float(centers[nbc][2])
                    c_l, c_a, c_b = float(centers[c_int][0]), float(centers[c_int][1]), float(centers[c_int][2])
                    c_ch = float(np.hypot(c_a, c_b))
                    nbc_is_bright_white = (nbc_l >= 80.0 and float(np.hypot(nbc_a, nbc_b)) < 24.0)
                    nbc_is_neutral_white = (nbc_l >= 86.0 and abs(nbc_a) < 5.0 and float(np.hypot(nbc_a, nbc_b)) < 20.0)
                    # Never stroke-dilate thin bright-white steam/highlight slivers over warm mid/bright backgrounds
                    if c_l >= 84.0 and c_ch <= 20.0 and nbc_l >= 50.0 and nbc_b >= 15.0:
                        continue
                    # Preserve dark structural ink AND interior cool-blue crest motifs (e.g. noren bowl chopsticks)
                    # enclosed inside bright neutral white cloth — NEVER splitting narrow white panels edge-to-edge!
                    c_is_enclosed_cool_crest = (
                        nbc_is_neutral_white
                        and c_b <= -6.0
                        and c_l < 58.0
                        and dom_frac >= 0.88
                    )
                    c_is_dark_or_cool_ink = (c_l < 40.0) or c_is_enclosed_cool_crest
                    # Also allow tall vertical high-contrast panel slits (e.g. warm Amber/Bronze interior seen through
                    # left noren curtain panel gap!) sandwiched left-and-right by neutral bright white cloth!
                    is_vertical_panel_slit = False
                    if (
                        nbc_is_neutral_white
                        and (not c_is_dark_or_cool_ink)
                        and c_l <= 72.0
                        and float(np.linalg.norm(centers[c_int] - centers[nbc])) >= 38.0
                        and h0 >= max(16, int(round(3.0 * max(w0, 1))))
                    ):
                        sub_sl = lab[y1:y2, x1:x2]
                        sw_sl = sub_sl.shape[1]
                        l_hits, r_hits = 0, 0
                        sl_ys, sl_xs = np.where(comp_c)
                        for sy_i, sx_i in zip(sl_ys, sl_xs):
                            lx = max(0, int(sx_i) - 4)
                            rx = min(sw_sl - 1, int(sx_i) + 4)
                            if (sub_sl[sy_i, lx:int(sx_i)] == nbc).any():
                                l_hits += 1
                            if (sub_sl[sy_i, int(sx_i) + 1:rx + 1] == nbc).any():
                                r_hits += 1
                        if len(sl_ys) > 0 and (l_hits / len(sl_ys)) >= 0.45 and (r_hits / len(sl_ys)) >= 0.45:
                            is_vertical_panel_slit = True
                    if nbc_is_bright_white and (not c_is_dark_or_cool_ink) and (not is_vertical_panel_slit):
                        continue
                    # Use crisp stroke radius: avoid over-bloating dark tile grooves over cool slate-blue roofs,
                    # while keeping dark/warm vertical noren panel slits cleanly open (>=1.0mm cuttable notch) at r_s!
                    r_use = r_s
                    if c_l < 36.0 and nbc_b <= -6.0 and nbc_l >= 32.0:
                        r_use = max(1, int(round(0.30 * min_width_mm * ppm)))
                    elif nbc_is_neutral_white and c_b <= -6.0 and c_l < 65.0:
                        r_use = max(1, int(round(0.30 * min_width_mm * ppm)))
                    sm_full = np.zeros_like(sliver)
                    sm_full[y1:y2, x1:x2] = cv2.dilate(sk_c.astype(np.uint8), _disk(r_use)).astype(bool)
                    strokes.append((c_int, sm_full))
                    sliver[y1:y2, x1:x2] &= ~comp_c
            unknown |= sliver
        # Protect small high-contrast focal features (cat ears/eyes, white ramen bowl/steam, vivid lanterns, golden stars, rosy cheeks)
        eff_a_px = a_px
        if centers is not None:
            Ls, a_s, b_s = centers[c_int]
            ch_s = float(np.hypot(a_s, b_s))
            if float(Ls) > 80.0 or ch_s > 28.0 or float(Ls) < 32.0:
                eff_a_px = 0.45 * a_px
        n, cc, st, _ = cv2.connectedComponentsWithStats(opened.astype(np.uint8), connectivity=8)
        small = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] < eff_a_px]
        if small:
            unknown |= np.isin(cc, small)
        # Absorb linear cross-fade transition bands (e.g. exact_frame_fit top sky-to-foliage blend strips)
        # that survived MORPH_OPEN: high aspect ratio (>=4:1), narrow (<=2.4mm), strictly sandwiched between
        # two opposite-side neighbor colors whose LAB segment passes within <=12 dE of centers[c_int].
        if centers is not None and n > 1:
            max_band_thick_px = max(10, int(round(2.4 * ppm)))
            max_band_area_px = int(round(0.015 * total_px))
            small_set = set(small)
            for lbl_b in range(1, n):
                if lbl_b in small_set:
                    continue
                area_b = int(st[lbl_b, cv2.CC_STAT_AREA])
                if area_b > max_band_area_px:
                    continue
                x0b, y0b, w0b, h0b = (
                    int(st[lbl_b, 0]),
                    int(st[lbl_b, 1]),
                    int(st[lbl_b, 2]),
                    int(st[lbl_b, 3]),
                )
                min_dim = min(w0b, h0b)
                max_dim = max(w0b, h0b)
                if min_dim > max_band_thick_px or max_dim < 4 * max(min_dim, 1):
                    continue
                y1b, y2b = max(0, y0b - 2), min(H, y0b + h0b + 2)
                x1b, x2b = max(0, x0b - 2), min(W, x0b + w0b + 2)
                comp_b = cc[y1b:y2b, x1b:x2b] == lbl_b
                dt_b = cv2.distanceTransform(comp_b.astype(np.uint8), cv2.DIST_L2, 5)
                if 2.0 * float(dt_b.max()) / max(float(ppm), 1e-6) > 2.4:
                    continue
                ring_b = (cv2.dilate(comp_b.astype(np.uint8), k3) > 0) & (~comp_b)
                nb_b = lab[y1b:y2b, x1b:x2b][ring_b]
                nb_b = nb_b[(nb_b >= 0) & (nb_b != c_int)]
                if nb_b.size < 16:
                    continue
                bc_b = np.bincount(nb_b)
                if len(bc_b) < 2:
                    continue
                c1_b = int(bc_b.argmax())
                n1_b = int(bc_b[c1_b])
                bc_b[c1_b] = 0
                c2_b = int(bc_b.argmax())
                n2_b = int(bc_b[c2_b])
                if n1_b < 0.20 * nb_b.size or n2_b < 0.20 * nb_b.size or (n1_b + n2_b) < 0.78 * nb_b.size:
                    continue
                p1_b, p2_b, pc_b = centers[c1_b], centers[c2_b], centers[c_int]
                v_b = p2_b - p1_b
                v2_b = float(np.dot(v_b, v_b))
                if v2_b < 18.0 * 18.0:
                    continue
                t_b = float(np.dot(pc_b - p1_b, v_b)) / v2_b
                if not (0.12 <= t_b <= 0.88):
                    continue
                proj_b = p1_b + t_b * v_b
                if float(np.linalg.norm(pc_b - proj_b)) > 12.0:
                    continue
                # Require opposite-side sandwiching along the thin axis (top vs bottom for horizontal bands)
                sub_lab = lab[y1b:y2b, x1b:x2b]
                if w0b >= h0b:
                    top_band = (np.roll(comp_b, -1, axis=0) & (~comp_b))
                    top_band[-1, :] = False
                    bot_band = (np.roll(comp_b, 1, axis=0) & (~comp_b))
                    bot_band[0, :] = False
                    side_a, side_b = sub_lab[top_band], sub_lab[bot_band]
                else:
                    left_band = (np.roll(comp_b, -1, axis=1) & (~comp_b))
                    left_band[:, -1] = False
                    right_band = (np.roll(comp_b, 1, axis=1) & (~comp_b))
                    right_band[:, 0] = False
                    side_a, side_b = sub_lab[left_band], sub_lab[right_band]
                if side_a.size < 8 or side_b.size < 8:
                    continue
                opp_1 = (float((side_a == c1_b).mean()) >= 0.65 and float((side_b == c2_b).mean()) >= 0.65)
                opp_2 = (float((side_a == c2_b).mean()) >= 0.65 and float((side_b == c1_b).mean()) >= 0.65)
                if opp_1 or opp_2:
                    unknown[y1b:y2b, x1b:x2b] |= comp_b

    if unknown.any():
        if not unknown.all():
            lab_pre_fill = lab.copy()
            _, (iy, ix) = ndimage.distance_transform_edt(unknown, return_indices=True)
            lab = lab[iy, ix]
            # Barrier-aware unknown fill: pixels sitting on a dark/warm barrier between distinct pre-cleaning bright
            # components (e.g. broth/sill between ramen bowl & steam) MUST fill from non-bright neighbors, NEVER white!
            bar_unk = unknown & pre_barrier_mask
            if bar_unk.any() and bright_neu_all:
                non_bright_known = (~unknown) & (~np.isin(lab_pre_fill, bright_neu_all))
                if non_bright_known.any():
                    _, (iy_nb, ix_nb) = ndimage.distance_transform_edt(~non_bright_known, return_indices=True)
                    lab[bar_unk] = lab_pre_fill[iy_nb[bar_unk], ix_nb[bar_unk]]
        else:
            # 100% sub-cuttable micro-texture (e.g. 2px checkerboard with zero cuttable >=min_width_mm regions):
            # collapse to cuttable-scale modal labels via median filter so downstream region growth never spins on ~40k specks!
            k_fb = max(5, int(round(1.5 * float(ppm))) | 1)
            lab = cv2.medianBlur(lab.astype(np.uint8), min(k_fb, 15)).astype(lab.dtype)
    if centers is not None and len(strokes) > 1:
        # Paint lighter/warm strokes first and darker/cool-blue structural strokes last so shadow specks never break blue motifs
        strokes.sort(key=lambda item: float(centers[item[0]][0]), reverse=True)
    for c_int, sm in strokes:
        lab[sm] = c_int
    # Reconnect small bright neutral foreground segments (e.g. striped calico cat tail pebbles) separated by
    # narrow <=2.2mm gaps from a larger same-color body in the lower half — NEVER bridging floating steam wisps
    # across bright golden broth/windows (L*>=72, b*>=26) onto a ramen bowl into a fishhook!
    if centers is not None:
        text_excl = np.zeros((H, W), dtype=bool)
        for tb in (text_boxes or []):
            tx1, ty1, tx2, ty2 = tb["bbox_px"]
            text_excl[max(0, ty1 - 4):min(H, ty2 + 4), max(0, tx1 - 4):min(W, tx2 + 4)] = True
        dark_sky_cols = {
            idx for idx, ctr in enumerate(centers)
            if float(ctr[0]) < 36.0
        }
        bright_glow_cols = {
            idx for idx, ctr in enumerate(centers)
            if float(ctr[0]) >= 68.0 and float(ctr[2]) >= 30.0
        }
        max_gap_tail_px = max(8.0, 2.2 * float(ppm))
        max_gap_steam_px = max(6.0, 1.5 * float(ppm))
        br_thick_px = max(4, int(round(1.05 * float(ppm))))
        ppm2_cl = max(float(ppm * ppm), 1e-6)
        for c_w in np.unique(lab):
            c_wi = int(c_w)
            if c_wi < 0 or c_wi >= len(centers):
                continue
            Lw, aw, bw = float(centers[c_wi][0]), float(centers[c_wi][1]), float(centers[c_wi][2])
            if Lw < 84.0 or float(np.hypot(aw, bw)) > 20.0:
                continue
            for _iter_con in range(3):
                mw = (lab == c_wi) & (~text_excl)
                if not mw.any():
                    break
                nc_w, cc_w, st_w, ctr_w = cv2.connectedComponentsWithStats(mw.astype(np.uint8), connectivity=8)
                if nc_w <= 2:
                    break
                bridged_any = False
                for lbl_w in range(1, nc_w):
                    a_mm2 = float(st_w[lbl_w, cv2.CC_STAT_AREA]) / ppm2_cl
                    cy_w = float(ctr_w[lbl_w][1])
                    if cy_w < 0.48 * float(H) or a_mm2 < 1.2 or a_mm2 > 14.0:
                        continue
                    max_g = max_gap_tail_px if a_mm2 <= 6.5 else max_gap_steam_px
                    comp_w = cc_w == lbl_w
                    other_w = mw & (~comp_w)
                    if not other_w.any():
                        continue
                    dt_o, (ny_o, nx_o) = ndimage.distance_transform_edt(~other_w, return_indices=True)
                    ys_w, xs_w = np.where(comp_w)
                    dists_w = dt_o[ys_w, xs_w]
                    bi = int(np.argmin(dists_w))
                    d_best = float(dists_w[bi])
                    if d_best <= 1.0 or d_best > max_g:
                        continue
                    y1_b, x1_b = int(ys_w[bi]), int(xs_w[bi])
                    y2_b, x2_b = int(ny_o[y1_b, x1_b]), int(nx_o[y1_b, x1_b])
                    tgt_lbl = int(cc_w[y2_b, x2_b])
                    if tgt_lbl <= 0 or int(st_w[tgt_lbl, cv2.CC_STAT_AREA]) <= int(st_w[lbl_w, cv2.CC_STAT_AREA]) * 0.8:
                        continue
                    # Do not bridge across text boxes, deep night-sky background, or bright golden broth/window steam!
                    line_u8 = np.zeros((H, W), dtype=np.uint8)
                    cv2.line(line_u8, (x1_b, y1_b), (x2_b, y2_b), 1, thickness=br_thick_px)
                    line_m = (line_u8 > 0) & (~mw)
                    if not line_m.any() or (line_m & text_excl).any():
                        continue
                    if dark_sky_cols and np.isin(lab[line_m], list(dark_sky_cols)).any():
                        continue
                    if bright_glow_cols and np.isin(lab[line_m], list(bright_glow_cols)).any():
                        continue
                    lab[line_m] = c_wi
                    bridged_any = True
                if not bridged_any:
                    break
    for c_face, col_m in eye_collars:
        lab[col_m] = c_face
    for c_int, dm in focal_dots:
        lab[dm] = c_int
    return lab, sorted(keyline_cols)


def grow_layers_v7(labels, depth, seed, pad=0, centers=None, is_photo=False):
    """Front->back region growth prioritizing nearness^2.2, foreground hero/lantern depth, and back-layer skies."""
    rmap, rcol = _regions(labels)
    R = len(rcol)
    area = np.bincount(rmap[rmap >= 0], minlength=R).astype(np.float64)
    dsum = np.bincount(rmap[rmap >= 0], weights=depth[rmap >= 0], minlength=R)
    rdep = dsum / np.maximum(area, 1)
    H, W = rmap.shape
    ih = max(1, H - 2 * pad)
    h_in = max(2, int(0.03 * ih))
    top_ids = set(np.unique(rmap[pad:pad + h_in, pad:W - pad])) - {-1}
    total_px = max(float((rmap >= 0).sum()), 1.0)
    ys_grid = np.broadcast_to(np.arange(H, dtype=np.float64)[:, None], (H, W))
    ysum = np.bincount(rmap[rmap >= 0], weights=(ys_grid[rmap >= 0] - float(pad)) / float(ih), minlength=R)
    rcy = ysum / np.maximum(area, 1)

    assigned = np.full(R, -1, dtype=np.int32)
    union = seed.copy()
    k3 = np.ones((3, 3), np.uint8)
    layers = []
    while (assigned < 0).any():
        ring = cv2.dilate(union.astype(np.uint8), k3).astype(bool) & ~union
        touch = [int(t) for t in np.unique(rmap[ring]) if t >= 0 and assigned[t] < 0]
        if not touch:
            seed_scores = np.where(assigned < 0, (rdep ** 2.2 + 0.01) * (area ** 0.25), -1.0)
            touch = [int(np.argmax(seed_scores))]
        by_col = {}
        for t in touch:
            by_col.setdefault(int(rcol[t]), []).append(t)
        best = None
        for c, ids in by_col.items():
            a = area[ids].sum()
            near = float((rdep[ids] * area[ids]).sum() / max(a, 1))
            cy_c = float((rcy[ids] * area[ids]).sum() / max(a, 1))
            if pad == 0:
                # Flat 2D die-cuts: balance depth with area so major body planes grow before peripheral accents (star/flame coalesce!)
                score = ((near ** 1.1) + 0.18) * (a ** 0.50)
            else:
                eff_near = near
                col_boost = 1.0
                if centers is not None and 0 <= c < len(centers):
                    Lc, ac, bc = float(centers[c][0]), float(centers[c][1]), float(centers[c][2])
                    chc = float(np.hypot(ac, bc))
                    if is_photo:
                        # Truthful surface-highlight 7-layer landscape Z-order on photo shadowboxes:
                        # Framing pines > warm cabin timber/canoe (Mocha Clay) > bright neutral snow-cap chevrons &
                        # unobstructed weathered-wood pier (Dove Grey, IN FRONT OF Charcoal rock & lake!) >
                        # unbroken dark alpine mountain peaks & calm lake (Charcoal) > recessed glowing cabin windows
                        # (Amber Ochre) > dusk clouds (Slate Pewter) > sunset sky (Apricot)!
                        if Lc >= 46.0 and ac >= 10.0 and bc >= 30.0 and chc >= 36.0 and a < 0.04 * total_px and 0.35 <= cy_c <= 0.78:
                            eff_near = min(eff_near, 0.24)
                            col_boost *= 0.20
                        elif 30.0 <= Lc <= 56.0 and ac >= 4.0 and bc >= 8.0 and chc < 36.0 and near >= 0.45:
                            eff_near = max(eff_near, 0.80)
                            col_boost = max(col_boost, 2.2)
                        elif Lc >= 64.0 and chc <= 12.0 and near >= 0.25:
                            eff_near = max(eff_near, 0.64)
                            col_boost = max(col_boost, 2.6)
                        elif 20.0 <= Lc <= 38.0 and chc <= 12.0 and near < 0.78:
                            eff_near = min(max(eff_near, 0.40), 0.46)
                            col_boost *= 0.75
                    # Vivid hanging true-red foreground accents (e.g. red lanterns under eaves: a* > 37 and a* >= b* - 2,
                    # NEVER orange/brown Copper Bronze or Amber Ochre woodwork!) grow IN FRONT OF storefront walls
                    elif ac > 37.0 and ac >= (bc - 2.0) and chc > 44.0 and a < 0.06 * total_px and 0.35 <= cy_c <= 0.72 and near >= 0.30:
                        eff_near = max(eff_near, 0.80)
                        col_boost = max(col_boost, 3.6)
                    # Foreground bright neutral/cream subjects (e.g. calico cat & white ramen bowl) stay IN FRONT OF walls & windows
                    elif Lc >= 82.0 and chc <= 22.0 and 0.42 <= cy_c <= 0.88 and near >= 0.25:
                        eff_near = max(eff_near, 0.90)
                        col_boost = max(col_boost, 8.0)
                        if any(c == lc for lc, _ in layers[:6]):
                            col_boost *= 1.8
                    # Recessed warm interior yellow/buttercream window glow stays BEHIND foreground counter (0.51..0.60),
                    # calico cat & ramen bowl (0.90+), and hanging red lanterns, while staying IN FRONT OF roof (0.29..0.35) & trees (0.14)!
                    elif Lc >= 72.0 and bc >= 32.0 and ac <= 20.0 and chc >= 34.0 and 0.35 <= cy_c <= 0.82 and near >= 0.28:
                        eff_near = min(eff_near, 0.46)
                        col_boost *= 0.80
                score = ((eff_near ** 2.2) + 0.01) * (a ** 0.25) * col_boost
                # Defer tiny (<18 mm^2) non-hero foreground speck-layers slightly on framed illustrations so they
                # accumulate into clean batched sheets instead of fragmenting major planes like Copper Bronze into 35 slices!
                if (not is_photo) and centers is not None and 0 <= c < len(centers):
                    if a < 0.0009 * total_px and col_boost <= 1.0 and float(centers[c][0]) >= 34.0:
                        score *= 0.35
                    # Foreground & same-family color cohesion: keep fragmented pieces of the same cardstock sheet together
                    if len(layers) >= 1:
                        c_lab_v = centers[c]
                        for back_step, (prev_c, prev_ids) in enumerate(reversed(layers[-3:]), start=1):
                            if not (0 <= prev_c < len(centers)):
                                continue
                            de_prev = 0.0 if c == prev_c else float(np.linalg.norm(c_lab_v - centers[prev_c]))
                            if de_prev <= 12.0:
                                prev_a = float(area[prev_ids].sum())
                                prev_near = float((rdep[prev_ids] * area[prev_ids]).sum() / max(prev_a, 1.0))
                                if (back_step <= 2 and abs(near - prev_near) <= 0.22) or (near >= 0.45 and abs(near - prev_near) <= 0.26):
                                    score *= (3.8 if back_step == 1 else (2.6 if back_step == 2 else 1.8))
                                    break
                elif len(layers) >= 2 and c == layers[-2][0] and near >= 0.48:
                    score *= 2.2
            # Push distant non-foliage upper sky & clouds strictly behind mountains/roofs/foreground:
            # on photo landscapes, honor _build_photo_shadowbox_depth strata strictly:
            #   Band 0 (warm sunset glow <=0.10): backmost (score *= 0.004) so sunset sits BEHIND dusk clouds & alpine peaks!
            #   Band 1 (cool upper dusk clouds/sky <0.22): behind alpine peaks & midground (score *= 0.05), IN FRONT OF sunset!
            # Never apply the harsh 0.005 top-border penalty on photo landscapes (that pushed dusk clouds behind the sunset!).
            is_green_c = (centers is not None and 0 <= c < len(centers) and float(centers[c][1]) < -6.0)
            touches_top = any(t in top_ids for t in ids)
            if is_photo and (not is_green_c):
                # Evaluate sky-dominant fraction per region so small warm lake reflections never pull sunset sky into foreground!
                sky_area = sum(float(area[t]) for t in ids if float(rcy[t]) < 0.46 and float(rdep[t]) < 0.24)
                sunset_area = sum(float(area[t]) for t in ids if float(rcy[t]) < 0.46 and float(rdep[t]) <= 0.28)
                is_warm_sunset_col = (
                    centers is not None
                    and 0 <= c < len(centers)
                    and float(centers[c][0]) >= 52.0
                    and (float(centers[c][1]) > 5.0 or float(centers[c][2]) > 9.0)
                )
                if is_warm_sunset_col and sunset_area >= 0.40 * float(a):
                    score *= 0.002
                elif (near < 0.22 and cy_c < 0.40) or (touches_top and sky_area >= 0.45 * float(a)):
                    score *= 0.05
            elif (not is_green_c) and touches_top and near < 0.18 and cy_c < 0.34:
                score *= 0.05
            elif (not is_green_c) and touches_top and near < 0.45 and a > 0.12 * total_px:
                score *= 0.005
            if best is None or score > best[0]:
                best = (score, c, ids)
        _, c, ids = best
        assigned[ids] = len(layers)
        union |= np.isin(rmap, ids)
        # Collapse consecutive near-identical same-swatch foreground layers (dE<=11.0, e.g. split Terracotta
        # clusters #E26441 / #C95743) immediately so downstream merge_thin_layers never overflows hard_max_layers=20!
        if (
            (not is_photo)
            and pad > 0
            and centers is not None
            and layers
            and 0 <= c < len(centers)
            and 0 <= layers[-1][0] < len(centers)
            and float(np.linalg.norm(centers[c] - centers[layers[-1][0]])) <= 11.0
        ):
            prev_c_m, prev_ids_m = layers[-1]
            # Keep the color index with larger total area so dominant swatch wins cleanly
            if float(area[ids].sum()) > float(area[prev_ids_m].sum()):
                layers[-1] = (c, list(prev_ids_m) + list(ids))
            else:
                layers[-1] = (prev_c_m, list(prev_ids_m) + list(ids))
        else:
            layers.append((c, ids))

    # Post-growth 1-piece-preserving same-family consolidation (framed non-photo stacks only, dE <= 12.0):
    # consolidates fragmented same-swatch slices (e.g. 5 Terracotta / 4 Cream / 5 Dark Chocolate fragments)
    # BEFORE paint_stack_v8's merge_thin_layers(..., hard_max_layers=20) so distinct storefront hues like
    # Copper Bronze (~1165 mm^2, dE=21.4 from Amber Ochre) are NEVER destroyed by the hard_max_layers=20 26-dE tier!
    if (not is_photo) and pad > 0 and centers is not None and len(layers) > 18:
        adj_g = [set() for _ in range(R)]
        for ra, rb in (
            (rmap[:, :-1], rmap[:, 1:]),
            (rmap[:-1, :], rmap[1:, :]),
            (rmap[:-1, :-1], rmap[1:, 1:]),
            (rmap[:-1, 1:], rmap[1:, :-1]),
        ):
            mm = (ra != rb) & (ra >= 0) & (rb >= 0)
            if mm.any():
                for u_n, v_n in np.unique(np.stack([ra[mm], rb[mm]], axis=1), axis=0):
                    adj_g[int(u_n)].add(int(v_n))
                    adj_g[int(v_n)].add(int(u_n))
        seed_ring = cv2.dilate(seed.astype(np.uint8), k3).astype(bool) & (~seed)
        seed_adj_nodes = set(int(x) for x in np.unique(rmap[seed_ring]) if int(x) >= 0)

        def _graph_1piece(nodes_set):
            if len(nodes_set) <= 1:
                return True
            start = next(iter(nodes_set))
            vis_s = {start}
            stk = [start]
            while stk:
                u_s = stk.pop()
                for v_s in adj_g[u_s]:
                    if v_s in nodes_set and v_s not in vis_s:
                        vis_s.add(v_s)
                        stk.append(v_s)
            return len(vis_s) == len(nodes_set)

        def _can_fold_1piece(cur_l, d_i, j_i):
            # Fold cur_l[d_i] into cur_l[j_i] keeping EVERY cumulative prefix (seed | U[0..k]) 1-piece!
            rd = set(cur_l[d_i][1])
            if not rd:
                return True
            if j_i == d_i + 1:
                return True
            # Build prefixes up to max(d_i, j_i)
            pref = set()
            prefs_c = []
            for idx_p in range(max(d_i, j_i) + 1):
                pref = pref | set(cur_l[idx_p][1])
                prefs_c.append(pref)
            if j_i < d_i:
                # Forward merge: U_new[j..d-1] = prefs_c[k] | rd. Connected iff every node in rd reaches prefs_c[j_i] (or seed) inside rd!
                anchor = prefs_c[j_i]
                reached = {r for r in rd if (r in seed_adj_nodes) or (not adj_g[r].isdisjoint(anchor))}
                if not reached:
                    return False
                stk = list(reached)
                while stk:
                    u_s = stk.pop()
                    for v_s in adj_g[u_s]:
                        if v_s in rd and v_s not in reached:
                            reached.add(v_s)
                            stk.append(v_s)
                return len(reached) == len(rd)
            # Backward merge (j_i > d_i + 1): check intermediate prefixes k in d_i..j_i-2 where U_new[k] = prefs_c[k+1] - rd
            for k_c in range(d_i, j_i - 1):
                sub_n = prefs_c[k_c + 1] - rd
                # Every node in sub_n must reach seed_adj_nodes within sub_n
                starts = [r for r in sub_n if r in seed_adj_nodes]
                if not starts:
                    return False
                vis_s = set(starts)
                stk = list(starts)
                while stk:
                    u_s = stk.pop()
                    for v_s in adj_g[u_s]:
                        if v_s in sub_n and v_s not in vis_s:
                            vis_s.add(v_s)
                            stk.append(v_s)
                if len(vis_s) != len(sub_n):
                    return False
            return True

        for tier_idx in range(3):
            if len(layers) <= 18:
                break
            while len(layers) > 18:
                n_cur = len(layers)
                best_fold = None
                for d_i in range(1, n_cur - 1):
                    cd_i = layers[d_i][0]
                    ad_i = float(area[layers[d_i][1]].sum())
                    cd_lab = centers[cd_i]
                    for j_i in range(n_cur):
                        if j_i == d_i:
                            continue
                        cj_i = layers[j_i][0]
                        cj_lab = centers[cj_i]
                        de_ij = 0.0 if cd_i == cj_i else float(np.linalg.norm(cd_lab - cj_lab))
                        if tier_idx == 0:
                            # Tier 0: same-swatch / close-tone consolidation (dE <= 16.0; preserves Copper Bronze vs Amber Ochre dE=21.4!)
                            if de_ij > 16.0:
                                continue
                        elif tier_idx == 1:
                            # Tier 1: same-hue foliage consolidation (e.g. Moss Olive -> Moss Green, both a* < -8, dE <= 25.0)
                            if not (float(cd_lab[1]) < -8.0 and float(cj_lab[1]) < -8.0 and de_ij <= 25.0):
                                continue
                        else:
                            # Tier 2: tiny (<38 mm^2) non-sole duplicate speck slices (where a >=4x larger same-family
                            # layer already exists, excluding bright white hero bowl right behind front dark chocolate)
                            # fold to adjacent/close neighbor so grow_layers_v7 stays <=20 and Copper Bronze survives!
                            is_tiny_dup = (ad_i < 0.0023 * total_px)
                            if not is_tiny_dup:
                                continue
                            has_big_sib = any(
                                k_s != d_i
                                and float(np.linalg.norm(centers[layers[k_s][0]] - cd_lab)) <= 12.0
                                and float(area[layers[k_s][1]].sum()) >= 3.5 * ad_i
                                for k_s in range(n_cur)
                            )
                            is_white_hero_bowl = (
                                d_i <= 4
                                and float(cd_lab[0]) >= 82.0
                                and float(np.hypot(float(cd_lab[1]), float(cd_lab[2]))) <= 22.0
                                and ad_i >= 0.0012 * total_px
                            )
                            if (not has_big_sib) or is_white_hero_bowl or de_ij > (42.0 if ad_i < 0.0015 * total_px else 34.0):
                                continue
                        # Never pull distant sky/foliage forward across foreground or push hero foreground deep behind sky
                        if abs(j_i - d_i) > 10 and ad_i > 0.015 * total_px:
                            continue
                        aj_i = float(area[layers[j_i][1]].sum())
                        if ad_i > aj_i * 1.15 and abs(j_i - d_i) > 1:
                            continue
                        # Keep eye-backing dark chocolate layer directly behind frontmost bright cream intact
                        if float(cd_lab[0]) < 34.0 and j_i < d_i:
                            if any(
                                float(centers[layers[m_k][0]][0]) >= 82.0
                                and float(np.hypot(float(centers[layers[m_k][0]][1]), float(centers[layers[m_k][0]][2]))) <= 22.0
                                for m_k in range(j_i + 1, d_i)
                            ):
                                continue
                        cost_f = (de_ij + 0.5) * (ad_i ** 0.5) * (1.0 + 0.12 * abs(j_i - d_i))
                        if best_fold is None or cost_f < best_fold[0]:
                            if _can_fold_1piece(layers, d_i, j_i):
                                best_fold = (cost_f, d_i, j_i)
                if best_fold is None:
                    break
                _, d_i, j_i = best_fold
                c_t, ids_t = layers[j_i]
                _, ids_s = layers[d_i]
                new_j = j_i if j_i < d_i else j_i - 1
                layers = [x for k_x, x in enumerate(layers) if k_x != d_i]
                layers[new_j] = (c_t, list(ids_t) + list(ids_s))

    return layers, rmap


def select_auto_bondings_v7(masks_b2f, ppm, foam_thick_mm=0.8, paper_thick_mm=0.25,
                            max_stack_mm=18.0, max_cantilever_mm=28.0, dot_d_mm=2.0, ds_factor=4):
    """Assign FOAM_TAPE vs FLAT_GLUE using 2mm foam dots, 50% area overlap, and p98<=28mm/max<=36mm."""
    H, W = masks_b2f[0].shape
    h_ds, w_ds = max(32, H // ds_factor), max(32, W // ds_factor)
    ppm_ds = float(ppm) / float(ds_factor)
    bondings = ["BASE"]
    cum_h = paper_thick_mm
    r_margin_mm = dot_d_mm * 0.5 + 0.15

    for i in range(1, len(masks_b2f)):
        m_ds = cv2.resize(masks_b2f[i].astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.15
        ov_ds = cv2.resize((masks_b2f[i] & masks_b2f[i - 1]).astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.50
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
        p98_geo = float(np.percentile(gdist_f[fin_f], 98)) if np.any(fin_f) else 999.0
        ok_foam = unreach == 0 and (max_geo <= max_cantilever_mm or (safe_pct >= 50.0 and p98_geo <= max_cantilever_mm and max_geo <= 36.0))
        if not ok_foam:
            bondings.append("FLAT_GLUE")
            cum_h += paper_thick_mm
        else:
            bondings.append("FOAM_TAPE")
            cum_h += paper_thick_mm + foam_thick_mm
    return bondings


def compute_depth_spearman_r(masks_b2f, depth, pad_px=0):
    """Measure Spearman rank correlation between Depth-Anything-V2 and frontmost visible sheet index."""
    H, W = masks_b2f[0].shape
    z_vis = np.zeros((H, W), dtype=np.int32)
    for i, m in enumerate(masks_b2f):
        z_vis[m] = i
    if pad_px > 0:
        z_vis = z_vis[pad_px:-pad_px, pad_px:-pad_px]
        fg = np.ones_like(z_vis, dtype=bool)
    else:
        fg = masks_b2f[0]
    ys, xs = np.where(fg)
    if len(ys) < 100:
        return 0.0
    step = max(1, len(ys) // 20000)
    d_s = depth[ys[::step], xs[::step]]
    z_s = z_vis[ys[::step], xs[::step]]
    if float(np.ptp(d_s)) < 1e-6 or float(np.ptp(z_s)) < 1e-6:
        return 0.0
    r = float(stats.spearmanr(d_s, z_s).statistic)
    return 0.0 if np.isnan(r) else round(r, 3)


def paint_stack_v7(img_rgb, w_mm, K=None, min_area_mm2=1.5, min_width_mm=0.80, pad_mm=5.0,
                   depth=None, max_layers=14, keep_strokes=True, ornate=False):
    """End-to-end Round 23 extractor with depth-first layer ordering, E12 keyline guard, and Ornate v3."""
    from .depth_helper import compute_depth_anything_v2

    H, W = img_rgb.shape[:2]
    ppm = W / float(w_mm)
    labels, centers, q_err = flatten_and_quantize(img_rgb, ppm, K=K)
    text_boxes = detect_subkerf_text(img_rgb, ppm)
    labels, keyline_cols = clean_labels_v7(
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

    layers, rmap = grow_layers_v7(lab_p, dep_p, seed, pad=pad)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=120.0, max_dE=18.0, max_layers=None, hard_max_layers=16)
    layers = merge_thin_layers(layers, rmap, centers, seed, carrier, ppm, min_visible_mm2=45.0, max_dE=22.0, max_layers=max_layers, hard_max_layers=16)
    sheets = build_sheets(rmap, layers, seed, carrier, ppm, min_strut_mm=1.0)
    hexes = [true_lab_to_rgb_hex(centers[c])[1] for c, _ in layers]

    masks = sheets[::-1]
    colors = hexes[::-1]
    ornate_chunks = 0
    if ornate:
        from .ornate_cutwork_v3 import carve_ornate_filigree_v3
        masks, ornate_chunks = carve_ornate_filigree_v3(masks, colors, img_rgb, ppm, text_boxes=text_boxes, pad_px=pad)

    pen_draw_paths = attach_pen_text_to_host_v6(masks, pad, ppm, text_boxes)
    bondings = select_auto_bondings_v7(masks, ppm)
    depth_r = compute_depth_spearman_r(masks, depth, pad_px=pad)
    n = len(masks)
    pieces = [cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1 for m in masks]
    return {
        "masks": masks, "colors": colors,
        "names": [f"L{i:02d}_{'Back' if i == 0 else 'Sheet'}_{colors[i].lstrip('#')}" for i in range(n)],
        "forced_modes": bondings, "pen_draw_paths": pen_draw_paths,
        "text_boxes": text_boxes, "keyline_colors_absorbed": len(keyline_cols),
        "ornate_chunks_carved": ornate_chunks, "depth_spearman_r": depth_r,
        "ppm": ppm, "pad_px": pad, "is_diecut": is_diecut, "carrier": carrier,
        "quant_mean_dE": round(q_err, 2), "pieces_back_to_front": pieces,
        "w_mm": w_mm + 2 * (0 if is_diecut else pad_mm),
    }
