import os
"""Generate text-safe arched, oval, and scalloped shadowbox mat frames with registration pinholes."""
import sys

import cv2
import numpy as np

from .geom_ops import make_aperture_mask_v2 as _make_aperture_mask_v2  # noqa: E402
from .hybrid_plane_csg import build_aperture_frame as _build_aperture_frame  # noqa: E402
from .registration_and_export import add_registration_pinholes  # noqa: E402


def resolve_min_rail_px(H, W, pad_px, ppm):
    """Canonical minimum solid perimeter rail width (px) shared by MatFrame & filigree."""
    return min(
        max(int(pad_px) + max(3, int(round(0.8 * float(ppm)))), int(round(5.8 * float(ppm)))),
        max(4, min(int(H), int(W)) // 4),
    )


def resolve_frame_aperture_params(
    H, W, pad_px, ppm, shape="arch", n_bevel_steps=2, bevel_step_mm=2.2, clamp_interior=False
):
    """Return (base_expand_mm, eff_bevel_step_mm) keeping side artwork & signs unclipped with sturdy outer rails."""
    base_expand = 0.0
    eff_step = float(bevel_step_mm)
    sh = str(shape or "").strip().lower()
    if clamp_interior or sh in ("", "none") or int(n_bevel_steps) < 1:
        return base_expand, eff_step
    ppm_f = max(float(ppm), 1e-6)
    in_w_mm = float(W - 2 * int(pad_px)) / ppm_f
    in_h_mm = float(H - 2 * int(pad_px)) / ppm_f
    min_dim = min(in_w_mm, in_h_mm)
    # Portrait / compact frames (e.g. 5x7 = 117x167.8mm interior): ease aperture cleanly so
    # edge-adjacent subjects (outer lanterns) and bottom signs (RAMEN HOUSE border) sit cleanly
    # inside fm0 with uniform border clearance while keeping outer mat rails sturdy (>=8.5mm side, >=5.8mm min).
    if 105.0 <= min_dim < 150.0:
        if sh == "scalloped":
            base_expand = 3.6
            if int(n_bevel_steps) >= 2:
                eff_step = min(eff_step, 1.55)
        elif sh == "oval":
            base_expand = 1.8
            if int(n_bevel_steps) >= 2:
                eff_step = min(eff_step, 1.55)
        else:
            base_expand = 3.0
            if int(n_bevel_steps) >= 2:
                eff_step = min(eff_step, 1.45)
    return base_expand, eff_step


def build_frame_aperture_window(
    H, W, pad_px, ppm, shape="arch", n_bevel_steps=2, bevel_step_mm=2.2,
    expand_offset_mm=0.0, text_boxes=None, text_margin_mm=5.5, clamp_interior=False,
):
    """Single source of truth for the exact MatFrame aperture window (True = hollow interior) at expand_offset_mm."""
    base_expand_mm, _ = resolve_frame_aperture_params(
        H, W, pad_px, ppm, shape=shape, n_bevel_steps=n_bevel_steps,
        bevel_step_mm=bevel_step_mm, clamp_interior=clamp_interior,
    )
    expand_mm = base_expand_mm + float(expand_offset_mm)
    tbs = text_boxes if text_boxes else None
    if text_margin_mm is None:
        ap = (
            _make_aperture_mask_v2(H, W, pad_px, ppm, shape=shape, expand_mm=expand_mm, text_boxes=tbs, text_margin_mm=4.5)
            & _make_aperture_mask_v2(H, W, pad_px, ppm, shape=shape, expand_mm=expand_mm, text_boxes=tbs, text_margin_mm=5.5)
        )
    else:
        ap = _make_aperture_mask_v2(
            H, W, pad_px, ppm, shape=shape, expand_mm=expand_mm,
            text_boxes=tbs, text_margin_mm=float(text_margin_mm),
        )
    min_rail_px = resolve_min_rail_px(H, W, pad_px, ppm)
    ap[:min_rail_px, :] = False
    ap[H - min_rail_px:, :] = False
    ap[:, :min_rail_px] = False
    ap[:, W - min_rail_px:] = False
    fm = ~ap
    n_cc, cc_m, st_m, _ = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
    if n_cc > 2:
        fm = cc_m == (1 + int(np.argmax(st_m[1:, cv2.CC_STAT_AREA])))
    return ~fm


def _spans_outer_frame_borders(mask: np.ndarray) -> bool:
    if mask.ndim != 2 or mask.shape[0] < 4 or mask.shape[1] < 4:
        return False
    m = mask > 0
    return (
        min(
            float(m[:2, :].any(axis=0).mean()),
            float(m[-2:, :].any(axis=0).mean()),
            float(m[:, :2].any(axis=1).mean()),
            float(m[:, -2:].any(axis=1).mean()),
        )
        >= 0.85
    )


def apply_shadowbox_frame_v2(masks_b2f, colors_b2f, bondings, ppm, pad_px, shape="arch",
                             n_bevel_steps=2, bevel_step_mm=2.2,
                             frame_swatch_hexes=("#EFE3C8", "#DDD0B8", "#EDE4D3"),
                             text_boxes=None, text_margin_mm=4.5, clamp_interior=False,
                             protect_tail=0):
    """Append n_bevel_steps+1 text-safe front mat frame sheets + punch 2 hidden-margin pinholes."""
    H, W = masks_b2f[0].shape
    frame_masks = []
    frame_colors = []
    frame_bondings = []

    _, eff_bevel_mm = resolve_frame_aperture_params(
        H, W, pad_px, ppm, shape=shape, n_bevel_steps=n_bevel_steps,
        bevel_step_mm=bevel_step_mm, clamp_interior=clamp_interior,
    )
    for k in range(n_bevel_steps + 1):
        ap_win = build_frame_aperture_window(
            H, W, pad_px, ppm, shape=shape, n_bevel_steps=n_bevel_steps,
            bevel_step_mm=bevel_step_mm, expand_offset_mm=k * eff_bevel_mm,
            text_boxes=text_boxes, text_margin_mm=text_margin_mm,
            clamp_interior=clamp_interior,
        )
        frame_masks.append(~ap_win)
        frame_colors.append(frame_swatch_hexes[min(k, len(frame_swatch_hexes) - 1)])
        frame_bondings.append("FOAM_TAPE")

    base_masks = [m.copy() for m in masks_b2f]
    base_colors = list(colors_b2f)
    base_bondings = list(bondings)
    if clamp_interior and frame_masks and len(base_masks) > 1:
        # Union innermost frame mask onto interior LED layers so zero rear backlight bleeds outside the arch corners,
        # and prune any interior layer that collapses bit-for-bit onto its predecessor or onto fm0 (0 duplicate cut mats!)
        fm0 = frame_masks[0]
        dedup_m = [base_masks[0]]
        dedup_c = [base_colors[0]]
        dedup_b = [base_bondings[0]]
        for idx in range(1, len(base_masks)):
            clamped = base_masks[idx] | fm0
            if not np.any(clamped ^ fm0):
                continue
            if not np.any(clamped ^ dedup_m[-1]):
                continue
            dedup_m.append(clamped)
            dedup_c.append(base_colors[idx])
            dedup_b.append(base_bondings[idx])
        base_masks, base_colors, base_bondings = dedup_m, dedup_c, dedup_b
    elif (not clamp_interior) and frame_masks and len(base_masks) > 1:
        # Guarantee 4-sided coplanar support beneath fm0: any non-banner interior layer above the highest
        # full-outer-border host that partially intrudes into hidden fm0 either trims fm0 cleanly (0% overlap)
        # or welds hidden fm0 (100% overlap) without altering a single visible pixel inside the aperture.
        fm0 = frame_masks[0] > 0
        fm_top = frame_masks[-1] > 0
        base0 = base_masks[0] > 0
        backing_bezel = fm0 & base0
        ppm_f = max(float(ppm), 1e-3)
        # Erode ONLY the inner aperture edge of the narrowest top frame bezel by 2.0 mm (leaving outer canvas borders intact):
        # if 0..(top_rail - 2.0 mm) is untouched, all frame rings already have >= 6.4 mm of 4-sided coplanar foam clearance
        # and interior vector_rings_mm stay 100% unmodified.
        ap_top_u8 = (~fm_top).astype(np.uint8)
        r_clear_px = max(2, int(round(2.0 * ppm_f)))
        k_clear = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clear_px + 1, 2 * r_clear_px + 1))
        outer_rabbet_core = fm_top & (~(cv2.dilate(ap_top_u8, k_clear) > 0)) & base0
        guard_end = max(1, len(base_masks) - max(0, int(protect_tail or 0)))
        h_idx = max(
            (k for k in range(guard_end) if _spans_outer_frame_borders(base_masks[k])),
            default=0,
        )
        min_trim_px = max(4, int(round(9.0 * ppm_f * ppm_f)))
        min_trim_r_px = 0.92 * ppm_f
        needs_rabbet_guard = any(
            0 < int(((base_masks[j] > 0) & outer_rabbet_core).sum()) and not _spans_outer_frame_borders(base_masks[j])
            for j in range(h_idx + 1, guard_end)
        )
        for j in (range(h_idx + 1, guard_end) if needs_rabbet_guard else ()):
            mj = base_masks[j] > 0
            ov_bz = int((mj & backing_bezel).sum())
            if ov_bz <= 0 or ov_bz >= int(backing_bezel.sum()):
                continue
            orig_cc = int(cv2.connectedComponents(mj.astype(np.uint8), connectivity=8)[0] - 1)
            chosen_j = None
            cand_trim = mj & (~backing_bezel)
            if cand_trim.any():
                n_tc, lbl_tc, st_tc, _ = cv2.connectedComponentsWithStats(cand_trim.astype(np.uint8), connectivity=8)
                trim_cc = int(n_tc - 1)
                if (
                    1 <= trim_cc <= orig_cc
                    and bool((cand_trim ^ (base_masks[j - 1] > 0)).any())
                    and (j + 1 >= len(base_masks) or bool((cand_trim ^ (base_masks[j + 1] > 0)).any()))
                ):
                    pieces_ok = True
                    for cid in range(1, n_tc):
                        if int(st_tc[cid, cv2.CC_STAT_AREA]) < min_trim_px:
                            pieces_ok = False
                            break
                        x0_c = int(st_tc[cid, cv2.CC_STAT_LEFT])
                        y0_c = int(st_tc[cid, cv2.CC_STAT_TOP])
                        w_c = int(st_tc[cid, cv2.CC_STAT_WIDTH])
                        h_c = int(st_tc[cid, cv2.CC_STAT_HEIGHT])
                        sub_c = (lbl_tc[y0_c:y0_c + h_c, x0_c:x0_c + w_c] == cid).astype(np.uint8)
                        dt_c = cv2.distanceTransform(np.pad(sub_c, 1, constant_values=0), cv2.DIST_L2, 5)
                        if float(dt_c.max()) < min_trim_r_px:
                            pieces_ok = False
                            break
                    if pieces_ok:
                        chosen_j = cand_trim
            if chosen_j is None:
                cand_weld = (mj | backing_bezel) & base0
                weld_cc = int(cv2.connectedComponents(cand_weld.astype(np.uint8), connectivity=8)[0] - 1)
                if (
                    bool((cand_weld ^ mj).any())
                    and 1 <= weld_cc <= orig_cc
                    and bool((cand_weld ^ (base_masks[j - 1] > 0)).any())
                    and (j + 1 >= len(base_masks) or bool((cand_weld ^ (base_masks[j + 1] > 0)).any()))
                    and bool((cand_weld ^ fm0).any())
                ):
                    chosen_j = cand_weld
            if chosen_j is not None:
                base_masks[j] = chosen_j

    all_masks = base_masks + frame_masks
    all_colors = base_colors + frame_colors
    all_bondings = base_bondings + frame_bondings
    all_masks_pin, pin_centers = add_registration_pinholes(all_masks, pad_px, ppm, hole_d_mm=1.8)
    return all_masks_pin, all_colors, all_bondings, pin_centers


def _outer_rect_mid_edge_ring_mm(w_mm, h_mm):
    """Return CW outer sheet boundary coordinates starting at the midpoint of the longest straight edge."""
    w = float(w_mm)
    h = float(h_mm)
    if h > w:
        ym = 0.5 * h
        return [(w, ym), (w, h), (0.0, h), (0.0, 0.0), (w, 0.0), (w, ym)]
    xm = 0.5 * w
    return [(xm, 0.0), (w, 0.0), (w, h), (0.0, h), (0.0, 0.0), (xm, 0.0)]


def build_frame_vector_layers(
    w_mm,
    h_mm,
    pad_mm=5.0,
    shape="arch",
    n_bevel_steps=2,
    bevel_step_mm=2.2,
    frame_swatch_hexes=("#EFE3C8", "#DDD0B8", "#EDE4D3"),
    ppm=5.0,
    clamp_interior=False,
):
    """Build exact analytical cubic Bezier vector rings/paths for framed shadowbox bezel layers."""
    sh = str(shape or "").strip().lower()
    if not sh or sh == "none":
        return []
    ppm_f = max(float(ppm), 1e-6)
    W = max(1, int(round(float(w_mm) * ppm_f)))
    H = max(1, int(round(float(h_mm) * ppm_f)))
    pad_px = max(0, int(round(float(pad_mm) * ppm_f)))
    base_expand_mm, eff_bevel_mm = resolve_frame_aperture_params(
        H, W, pad_px, ppm_f, shape=sh, n_bevel_steps=n_bevel_steps,
        bevel_step_mm=bevel_step_mm, clamp_interior=clamp_interior,
    )
    in_w_mm = max(1.0, float(w_mm) - 2.0 * float(pad_mm))
    in_h_mm = max(1.0, float(h_mm) - 2.0 * float(pad_mm))
    # Match apply_shadowbox_frame_v2 / make_aperture_mask_v2 outer bezel width so every frame layer
    # retains concealed >=3.0 mm perimeter FOAM_TAPE clearance with zero FLAT_GLUE downgrades.
    if sh in ("oval", "scalloped"):
        base_margin_mm = 10.0
    else:
        base_margin_mm = 7.5 if (min(in_w_mm, in_h_mm) >= 150.0) else 9.5
    n_steps = max(0, int(n_bevel_steps))
    step_mm = max(1.0, float(eff_bevel_mm))
    max_safe_inset = max(5.8, 0.38 * min(float(w_mm), float(h_mm)))
    min_outer_inset_mm = min(max(7.0, float(pad_mm) + 2.0), max_safe_inset)
    outer_inset_mm = max(
        min_outer_inset_mm,
        float(pad_mm) + base_margin_mm - float(base_expand_mm) - float(n_steps) * step_mm,
    )
    outer_ring_mid = _outer_rect_mid_edge_ring_mm(w_mm, h_mm)
    layers = []
    for k in range(n_steps + 1):
        inset_k = min(max_safe_inset, outer_inset_mm + float(n_steps - k) * step_mm)
        hex_k = frame_swatch_hexes[min(k, len(frame_swatch_hexes) - 1)]
        art = _build_aperture_frame(
            shape=sh,
            w_mm=float(w_mm),
            h_mm=float(h_mm),
            inset_mm=inset_k,
            fill_hex=hex_k,
            ppm=ppm_f,
            name=f"Frame_{sh}_{k}",
        )
        rings = art.get("rings_mm")
        if isinstance(rings, list) and len(rings) == 1 and isinstance(rings[0], dict):
            rings[0]["exterior"] = list(outer_ring_mid)
        layers.append(art)
    return layers
