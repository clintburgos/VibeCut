import os
"""Ornate filigree cutwork v3 (Round 23): tonal-harmonious delicate scalloped teardrop lace."""
import sys

import cv2
import numpy as np
from scipy import ndimage

from .cardstock_r13_core import rgb_to_true_lab  # noqa: E402
from .r19_core import repair_interior_necks_v8  # noqa: E402
from .ornate_cutwork_v2 import _edge_saliency_map  # noqa: E402


def _hex_lab(hx):
    h = hx.lstrip("#")
    return rgb_to_true_lab(np.array([[[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]]], dtype=np.uint8))[0, 0]


def detect_flat_chunks_v3(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=None, pad_px=0,
                          min_diam_mm=26.0, min_area_mm2=800.0):
    """Find large low-saliency non-white flat chunks with harmonious tonal contrast (10 <= dE <= 42) to layer below."""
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
        if (float(Ls) > 86.0 and float(np.hypot(a_s, b_s)) < 12.0) or not (10.0 <= dE_below <= 42.0):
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


def _delicate_lace_holes(H, W, ppm):
    """Fine scalloped teardrop lace windows (7.5mm x 9.5mm pitch) leaving >=1.5mm curved struts."""
    yy, xx = np.mgrid[0:H, 0:W]
    x_mm = xx / float(ppm)
    y_mm = yy / float(ppm)
    px, py = 7.5, 9.5
    row_idx = np.floor(y_mm / py)
    x_off = x_mm + 0.5 * px * (row_idx % 2)
    u = np.abs((x_off % px) - 0.5 * px)
    v = y_mm % py
    half_w = 0.28 * px * (0.25 + 0.75 * np.sin(np.pi * v / py))
    return (u < half_w) & (v > 1.3) & (v < py - 1.3)


def carve_ornate_filigree_v3(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=None, pad_px=0,
                             inset_mm=3.5, min_strut_mm=1.5):
    """Carve delicate lace filigree in tonal-harmonious low-saliency chunks while keeping every sheet 1 piece."""
    H, W = masks_b2f[0].shape
    chunks = detect_flat_chunks_v3(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=text_boxes, pad_px=pad_px)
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
