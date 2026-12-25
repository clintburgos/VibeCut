import os
"""Ornate filigree cutwork v2 (Round 22): saliency-guarded Art-Nouveau ogee filigree (protects white mats & fur)."""
import sys

import cv2
import numpy as np
from scipy import ndimage

from .cardstock_r13_core import rgb_to_true_lab  # noqa: E402
from .r19_core import repair_interior_necks_v8  # noqa: E402


def _edge_saliency_map(img_rgb, pad_px=0):
    """Normalized [0, 1] edge/contrast saliency map so focal faces/fur are never carved."""
    g = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    sob = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    sal = cv2.GaussianBlur(sob, (0, 0), 8.0)
    sal = sal / max(float(np.percentile(sal, 98)), 1.0)
    sal = np.clip(sal, 0.0, 1.0)
    return np.pad(sal, pad_px, mode="edge") if pad_px > 0 else sal


def detect_flat_chunks_v2(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=None, pad_px=0,
                          min_diam_mm=26.0, min_area_mm2=800.0):
    """Find large low-saliency non-white flat regions on layers 1..n-1 (excluding L0 & text)."""
    H, W = masks_b2f[0].shape
    n = len(masks_b2f)
    sal = _edge_saliency_map(img_rgb, pad_px=pad_px)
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
        hx = colors_b2f[i].lstrip("#")
        rgb_arr = np.array([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]], dtype=np.uint8)
        Ls, a_s, b_s = rgb_to_true_lab(rgb_arr)[0, 0]
        if float(Ls) > 86.0 and float(np.hypot(a_s, b_s)) < 12.0:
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


def _ogee_filigree_holes(H, W, ppm):
    """Smooth Art-Nouveau scalloped ogee arch windows leaving >=2.0mm curved struts."""
    yy, xx = np.mgrid[0:H, 0:W]
    x_mm = xx / float(ppm)
    y_mm = yy / float(ppm)
    px, py = 13.0, 16.0
    row_idx = np.floor(y_mm / py)
    x_off = x_mm + 0.5 * px * (row_idx % 2)
    u = np.abs((x_off % px) - 0.5 * px)
    v = y_mm % py
    half_w = 0.32 * px * (0.35 + 0.65 * np.sin(np.pi * v / py))
    return (u < half_w) & (v > 1.8) & (v < py - 1.8)


def carve_ornate_filigree_v2(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=None, pad_px=0,
                             inset_mm=3.5, min_strut_mm=1.5):
    """Carve Art-Nouveau ogee filigree in low-saliency non-white chunks while keeping every sheet 1 piece."""
    H, W = masks_b2f[0].shape
    chunks = detect_flat_chunks_v2(masks_b2f, colors_b2f, img_rgb, ppm, text_boxes=text_boxes, pad_px=pad_px)
    if not chunks:
        return masks_b2f, 0
    hole_pat = _ogee_filigree_holes(H, W, ppm)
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
