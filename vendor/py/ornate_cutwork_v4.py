import os
"""Ornate filigree cutwork v4 (Round 24): tuned tonal contrast (8<=dE<=55) and 18mm min chunk diameter."""
import sys

import cv2
import numpy as np
from scipy import ndimage

from .r19_core import repair_interior_necks_v8  # noqa: E402
from .ornate_cutwork_v2 import _edge_saliency_map  # noqa: E402
from .ornate_cutwork_v3 import _delicate_lace_holes, _hex_lab  # noqa: E402


def detect_flat_chunks_v4(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=None, pad_px=0,
                          min_diam_mm=18.0, min_area_mm2=500.0):
    """Find low-saliency non-white flat chunks >=18mm wide with tonal contrast 8<=dE<=55 to layer below."""
    H, W = masks_b2f[0].shape
    n = len(masks_b2f)
    sal = _edge_saliency_map(img_rgb, pad_px=pad_px)
    labs = [_hex_lab(c) for c in colors_b2f]
    excl = np.zeros((H, W), dtype=bool)
    if text_boxes:
        pad_txt = int(round(4.0 * ppm))
        for tb in text_boxes:
            x1, y1, x2, y2 = tb["bbox_px"]
            excl[max(0, y1 + pad_px - pad_txt):min(H, y2 + pad_px + pad_txt),
                 max(0, x1 + pad_px - pad_txt):min(W, x2 + pad_px + pad_txt)] = True

    chunks = []
    above = np.zeros((H, W), dtype=bool)
    for i in range(n - 1, 0, -1):
        Ls, a_s, b_s = labs[i]
        dE_below = float(np.linalg.norm(labs[i] - labs[i - 1]))
        if (float(Ls) > 86.0 and float(np.hypot(a_s, b_s)) < 12.0) or not (8.0 <= dE_below <= 55.0):
            above = above | masks_b2f[i]
            continue

        vis = masks_b2f[i] & ~above & ~excl
        above = above | masks_b2f[i]
        n_cc, cc, st, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            area_mm2 = float(st[cid, cv2.CC_STAT_AREA]) / (ppm * ppm)
            if area_mm2 < min_area_mm2:
                continue
            comp = cc == cid
            if float(sal[comp].mean()) >= 0.35:
                continue
            edt_mm = ndimage.distance_transform_edt(np.pad(comp, 1, constant_values=False))[1:-1, 1:-1] / float(ppm)
            if 2.0 * float(edt_mm.max()) >= min_diam_mm:
                chunks.append((i, comp, area_mm2))
    return chunks


def carve_ornate_filigree_v4(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=None, pad_px=0,
                             inset_mm=3.5, min_strut_mm=1.5):
    """Carve delicate lace filigree in tuned low-saliency chunks while keeping every sheet 1 piece."""
    H, W = masks_b2f[0].shape
    chunks = detect_flat_chunks_v4(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=text_boxes, pad_px=pad_px)
    if not chunks:
        return masks_b2f, 0
    hole_pat = _delicate_lace_holes(H, W, ppm)
    out = [m.copy() for m in masks_b2f]
    carved = 0
    for i, comp, _ in chunks:
        edt_mm = ndimage.distance_transform_edt(np.pad(comp, 1, constant_values=False))[1:-1, 1:-1] / float(ppm)
        safe_interior = edt_mm >= inset_mm
        trial = out[i] & ~(safe_interior & hole_pat)
        trial = repair_interior_necks_v8(trial, ppm, target_min_mm=min_strut_mm, clip_mask=out[0])
        n_cc, cc_m, st_m, _ = cv2.connectedComponentsWithStats(trial.astype(np.uint8), connectivity=8)
        if n_cc > 2:
            trial = cc_m == (1 + int(np.argmax(st_m[1:, cv2.CC_STAT_AREA])))
        out[i] = trial
        carved += 1
    return out, carved
