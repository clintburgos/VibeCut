import os
"""Ornate filigree cutwork module (Round 21): breaks up large flat cardstock chunks into machine-cut lattices."""
import sys

import cv2
import numpy as np
from scipy import ndimage

from .r19_core import repair_interior_necks_v8  # noqa: E402


def detect_flat_chunks(masks_b2f, ppm, text_boxes=None, pad_px=0, min_diam_mm=26.0, min_area_mm2=800.0):
    """Find large exposed flat regions on layers 1..n-1 (excluding L0 and padded text boxes)."""
    H, W = masks_b2f[0].shape
    n = len(masks_b2f)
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
        vis = masks_b2f[i] & ~above & ~excl
        above = above | masks_b2f[i]
        n_cc, cc, st, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            area_mm2 = float(st[cid, cv2.CC_STAT_AREA]) / (ppm * ppm)
            if area_mm2 < min_area_mm2:
                continue
            comp = cc == cid
            edt_mm = ndimage.distance_transform_edt(np.pad(comp, 1, constant_values=False))[1:-1, 1:-1] / float(ppm)
            if 2.0 * float(edt_mm.max()) >= min_diam_mm:
                chunks.append((i, comp, area_mm2))
    return chunks


def _lattice_holes(H, W, ppm, style="art_deco_lattice"):
    """Generate periodic geometric diamond-petal filigree holes with >=1.4mm struts."""
    yy, xx = np.mgrid[0:H, 0:W]
    x_mm = xx / float(ppm)
    y_mm = yy / float(ppm)
    pitch = 10.5  # mm
    u = np.abs(((x_mm + y_mm) % pitch) - 0.5 * pitch)
    v = np.abs(((x_mm - y_mm) % pitch) - 0.5 * pitch)
    # Diamond windows leaving >= 2.0mm diagonal ribs
    hole = (u + v) < (0.5 * pitch - 1.6)
    if style == "art_deco_lattice":
        # Add alternating scalloped circular medallions
        cx = np.abs((x_mm % (2 * pitch)) - pitch)
        cy = np.abs((y_mm % (2 * pitch)) - pitch)
        hole = hole & ((cx + cy) > 2.2)
    return hole


def carve_ornate_filigree(masks_b2f, ppm, text_boxes=None, pad_px=0, style="art_deco_lattice", inset_mm=3.5, min_strut_mm=1.4):
    """Carve machine-cut lattice windows inside large flat chunks on layers 1..n-1 while keeping every sheet 1 piece."""
    H, W = masks_b2f[0].shape
    chunks = detect_flat_chunks(masks_b2f, ppm, text_boxes=text_boxes, pad_px=pad_px)
    if not chunks:
        return masks_b2f, 0
    hole_pat = _lattice_holes(H, W, ppm, style=style)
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
        # Monotone containment: never shrink below deeper layers? Deeper layers stay >= trial automatically
        # because we only subtracted from out[i] and out[i-1] already contains out[i].
        out[i] = trial
        carved += 1
    return out, carved
