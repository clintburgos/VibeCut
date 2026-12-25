import os
"""
Real 48-Color Physical Cardstock Library & Palette Snapping (Round 25).

Modules (one sentence each):
  match_real_cardstock_swatches - map stack hexes to nearest physical cardstock swatches in CIE Lab without collapsing adjacent layers.
  snap_stack_to_real_cardstock  - recolor a stack with physical swatches and measure perceptual dE delta.
"""

import sys

import numpy as np


from .cardstock_r13_core import rgb_to_true_lab  # noqa: E402

CARDSTOCK_48 = [
    ("Pure White", "#FFFFFF"), ("Warm Ivory", "#F6F1E3"), ("Cream Parchment", "#EFE3C8"),
    ("Sandstone", "#DFC9A6"), ("Kraft Tan", "#C49E72"), ("Warm Caramel", "#A77447"),
    ("Cinnamon Bark", "#864D2A"), ("Espresso Brown", "#4E2B18"), ("Dark Chocolate", "#2F1B12"),
    ("Silver Mist", "#D7DBDF"), ("Dove Grey", "#AEB5BC"), ("Slate Pewter", "#6F7882"),
    ("Charcoal", "#3A3F45"), ("Midnight Black", "#17191C"),
    ("Blush Pink", "#F4C9CE"), ("Dusty Rose", "#D99499"), ("Coral Peach", "#EE9B82"),
    ("Terracotta", "#C95D3E"), ("Brick Red", "#A62E2A"), ("Crimson", "#C8232C"),
    ("Burgundy Wine", "#6E1E29"), ("Magenta Berry", "#C7326C"),
    ("Apricot", "#F6B885"), ("Tangerine", "#EB7A2D"), ("Burnt Orange", "#C9551E"),
    ("Marigold", "#F2A922"), ("Mustard Gold", "#D4962A"), ("Buttercream", "#F7E49C"),
    ("Lemon Yellow", "#F4D43B"),
    ("Mint Whisper", "#CBE6D0"), ("Sage Leaf", "#8FAE8B"), ("Moss Olive", "#6C7D47"),
    ("Meadow Green", "#4F9A49"), ("Emerald", "#1D7344"), ("Forest Pine", "#1B432C"),
    ("Seafoam", "#92CFC5"), ("Turquoise", "#2BA8A5"), ("Deep Teal", "#156B70"),
    ("Ice Blue", "#CDE4F2"), ("Sky Blue", "#86BEE0"), ("Cerulean", "#3B82B8"),
    ("Cobalt Blue", "#235391"), ("Midnight Navy", "#1B2A4A"),
    ("Lilac Mist", "#D5CBE3"), ("Soft Lavender", "#B49AC9"), ("Plum Violet", "#6B427B"),
    ("Deep Eggplant", "#3B2246"), ("Copper Bronze", "#9B623B"),
]

_SW_NAMES = [n for n, _ in CARDSTOCK_48]
_SW_HEXES = [h for _, h in CARDSTOCK_48]
_SW_RGB = np.array([[[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for h in _SW_HEXES]], dtype=np.uint8)
_SW_LAB = rgb_to_true_lab(_SW_RGB)[0]


def _hex_to_lab(hx):
    h = hx.lstrip("#")
    arr = np.array([[[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]]], dtype=np.uint8)
    return rgb_to_true_lab(arr)[0, 0]


def match_real_cardstock_swatches(colors_hex):
    """Map layer hexes to nearest physical swatches in CIE Lab while preserving adjacent layer contrast."""
    labs = [_hex_to_lab(c) for c in colors_hex]
    matched = []
    prev_idx = None
    for i, lab in enumerate(labs):
        dists = np.linalg.norm(_SW_LAB - lab[None, :], axis=1)
        order = np.argsort(dists)
        pick = int(order[0])
        if prev_idx is not None and pick == prev_idx and float(np.linalg.norm(labs[i] - labs[i - 1])) >= 10.0:
            pick = int(order[1])
        prev_idx = pick
        matched.append({
            "layer_idx": i, "orig_hex": colors_hex[i].upper(),
            "swatch_name": _SW_NAMES[pick], "swatch_hex": _SW_HEXES[pick],
            "swatch_dE": round(float(dists[pick]), 2),
        })
    return matched


def snap_stack_to_real_cardstock(masks_b2f, colors_b2f, pad_px, pen_draw_paths, img_rgb):
    """Recolor a stack with matched physical swatches and measure composite dE vs unconstrained RGB."""
    from .stack_painter_v5 import composite_flat_v5
    swatches = match_real_cardstock_swatches(colors_b2f)
    snapped_hexes = [s["swatch_hex"] for s in swatches]
    comp_orig = composite_flat_v5(masks_b2f, colors_b2f, pad_px, pen_draw_paths)
    comp_snap = composite_flat_v5(masks_b2f, snapped_hexes, pad_px, pen_draw_paths)
    dE_orig = float(np.linalg.norm(rgb_to_true_lab(img_rgb) - rgb_to_true_lab(comp_orig), axis=2).mean())
    dE_snap = float(np.linalg.norm(rgb_to_true_lab(img_rgb) - rgb_to_true_lab(comp_snap), axis=2).mean())
    unique_sw = len({s["swatch_name"] for s in swatches})
    return {
        "swatches": swatches, "snapped_hexes": snapped_hexes,
        "comp_orig": comp_orig, "comp_snap": comp_snap,
        "dE_orig": round(dE_orig, 2), "dE_snap": round(dE_snap, 2),
        "dE_delta": round(dE_snap - dE_orig, 2), "unique_swatches": unique_sw,
    }
