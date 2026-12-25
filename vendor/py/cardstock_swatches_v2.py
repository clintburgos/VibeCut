import os
"""
Real 72-Color Physical Cardstock Library & Native Palette-Constrained Quantization (Round 26).

Modules (one sentence each):
  match_real_cardstock_72  - map layer hexes to nearest distinct physical swatches in CARDSTOCK_72.
  quantize_to_cardstock_72 - quantize an image directly onto distinct CARDSTOCK_72 swatches before layer growth.
"""

import sys

import cv2
import numpy as np


from .cardstock_r13_core import rgb_to_true_lab  # noqa: E402
from .cardstock_swatches import CARDSTOCK_48  # noqa: E402

CARDSTOCK_72 = CARDSTOCK_48 + [
    ("Warm Linen", "#EDE4D3"), ("Oatmeal Cream", "#DDD0B8"), ("Soft Peach", "#F5C9B0"),
    ("Warm Terracotta", "#B84D35"), ("Soft Coral", "#E87A70"), ("Petal Blush", "#F5D9DE"),
    ("Pale Butter", "#F9EBB2"), ("Honey Gold", "#E5B44B"), ("Amber Ochre", "#C67D24"),
    ("Pale Sage", "#B8CCB4"), ("Soft Eucalyptus", "#779F8A"), ("Moss Green", "#537345"),
    ("Deep Pine", "#183626"), ("Soft Sky Teal", "#7CC3C8"), ("Ocean Teal", "#227C88"),
    ("Deep Ocean Blue", "#154360"), ("Dusty Blue", "#6C8EAD"), ("Powder Blue", "#B5D0E6"),
    ("Slate Navy", "#28374E"), ("Pewter Mist", "#929BA3"), ("Warm Taupe", "#9E8D7F"),
    ("Mocha Clay", "#7A5B4B"), ("Mauve Berry", "#995770"), ("Dusty Plum", "#734B67"),
]

_SW72_NAMES = [n for n, _ in CARDSTOCK_72]
_SW72_HEXES = [h for _, h in CARDSTOCK_72]
_SW72_RGB = np.array([[[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for h in _SW72_HEXES]], dtype=np.uint8)
_SW72_LAB = rgb_to_true_lab(_SW72_RGB)[0]


def match_real_cardstock_72(colors_hex):
    """Map layer hexes to nearest physical CARDSTOCK_72 swatches while preserving same-color sub-layer splits."""
    matched = []
    prev_idx = None
    prev_lab = None
    for i, hx in enumerate(colors_hex):
        h = hx.lstrip("#")
        r_ch, g_ch, b_ch = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        lab = rgb_to_true_lab(np.array([[[r_ch, g_ch, b_ch]]], dtype=np.uint8))[0, 0]
        dists = np.linalg.norm(_SW72_LAB - lab[None, :], axis=1)
        order = np.argsort(dists)
        pick = int(order[0])
        is_vivid_srgb_blue = (b_ch - max(r_ch, g_ch) >= 80) and (r_ch <= g_ch + 25)
        # Counter CIE76's blue->purple Abney warp on vivid sRGB blues (#0000FF -> Cobalt Blue, never Plum Violet)
        if is_vivid_srgb_blue:
            sw_r, sw_g, _ = _SW72_RGB[0, pick]
            if int(sw_r) > int(sw_g) + 20:
                for cand in order[1:]:
                    ci = int(cand)
                    cr, cg, _ = _SW72_RGB[0, ci]
                    if int(cr) <= int(cg) + 15:
                        pick = ci
                        break
        # Only separate distinct adjacent colors (>= 8 dE) when a genuinely close, hue-aligned alternative exists
        if prev_idx is not None and pick == prev_idx and prev_lab is not None and float(np.linalg.norm(lab - prev_lab)) >= 8.0:
            d0 = float(dists[pick])
            chroma_t = float(np.hypot(lab[1], lab[2]))
            for cand in order:
                ci = int(cand)
                if ci == pick:
                    continue
                d1 = float(dists[ci])
                if d1 > d0 + 14.0 or d1 > 26.0:
                    break
                if is_vivid_srgb_blue:
                    cr, cg, _ = _SW72_RGB[0, ci]
                    if int(cr) > int(cg) + 20:
                        continue
                if chroma_t >= 18.0:
                    clab = _SW72_LAB[ci]
                    chroma_c = float(np.hypot(clab[1], clab[2]))
                    if chroma_t >= 28.0 and chroma_c < 8.0:
                        continue
                    if chroma_c >= 12.0:
                        cos_h = float(lab[1] * clab[1] + lab[2] * clab[2]) / max(chroma_t * chroma_c, 1e-6)
                        if float(np.degrees(np.arccos(np.clip(cos_h, -1.0, 1.0)))) > 32.0:
                            continue
                pick = ci
                break
        prev_idx = pick
        prev_lab = lab
        matched.append({
            "layer_idx": i, "orig_hex": hx.upper(),
            "swatch_name": _SW72_NAMES[pick], "swatch_hex": _SW72_HEXES[pick],
            "swatch_dE": round(float(dists[pick]), 2),
        })
    return matched


def quantize_to_cardstock_72(img_rgb, ppm, K_max=12):
    """Quantize image into <=K_max distinct CARDSTOCK_72 swatches before layer growth."""
    from .stack_painter import flatten_and_quantize
    _, centers, _ = flatten_and_quantize(img_rgb, ppm, k_min=6, k_max=K_max, target_dE=4.5, target_p98_dE=16.0)
    used = set()
    chosen_idxs = []
    for c in centers:
        dists = np.linalg.norm(_SW72_LAB - c[None, :], axis=1)
        for idx in np.argsort(dists):
            idx = int(idx)
            if idx not in used:
                used.add(idx)
                chosen_idxs.append(idx)
                break
    pal_lab = _SW72_LAB[chosen_idxs].astype(np.float32)
    flat = cv2.pyrMeanShiftFiltering(img_rgb, sp=max(2, int(round(0.8 * ppm))), sr=16)
    lab = rgb_to_true_lab(flat).reshape(-1, 3).astype(np.float32)
    d = np.linalg.norm(lab[:, None, :] - pal_lab[None, :, :], axis=2)
    lbl = np.argmin(d, axis=1)
    err = float(d[np.arange(len(lab)), lbl].mean())
    swatch_meta = [{"swatch_name": _SW72_NAMES[idx], "swatch_hex": _SW72_HEXES[idx]} for idx in chosen_idxs]
    return lbl.reshape(img_rgb.shape[:2]).astype(np.int32), pal_lab, err, swatch_meta
