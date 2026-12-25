"""Carve peel-safe, foam-safe, staggered horizontal reflection slits into a water cardstock layer to backlight deeper sheets."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .contour_lattices import mask_to_shapely_geom_mm, synthesize_contour_lattice_overlay
from .semantic_detail_triage import (
    _color_to_lab,
    _disk_kernel,
    _is_peel_safe_single_cc,
    _padded_edt,
    _rgb_to_lab,
)


def _shadow_well_slit_height_mm(delta_k: int, foam_thickness_mm: float = 1.6) -> float:
    """Shadow-Well Optical Law: widen deeper slits so oblique ambient light illuminates recessed sheets."""
    z_well = float(max(1, int(delta_k))) * float(foam_thickness_mm)
    return float(np.clip(max(1.55, 0.55 * z_well), 1.55, 2.80))


def _stamp_horizontal_pill(shape_hw: Tuple[int, int], y_c: int, x0: int, x1: int, h_px: float) -> np.ndarray:
    """Rasterize a smooth horizontal rounded-pill aperture with 180 deg semicircular endcaps (0 hairpins)."""
    H, W = shape_hw
    rad = max(2, int(math.ceil(0.5 * h_px)))
    cx0 = max(rad, min(W - 1 - rad, int(x0) + rad))
    cx1 = max(rad, min(W - 1 - rad, int(x1) - rad))
    cy = max(rad, min(H - 1 - rad, int(y_c)))
    if cx1 < cx0:
        cx0 = cx1 = max(rad, min(W - 1 - rad, (int(x0) + int(x1)) // 2))
    canvas = np.zeros((H, W), dtype=np.uint8)
    cv2.line(canvas, (cx0, cy), (cx1, cy), 1, thickness=2 * rad)
    cv2.circle(canvas, (cx0, cy), rad, 1, -1)
    cv2.circle(canvas, (cx1, cy), rad, 1, -1)
    return canvas > 0


def _column_reflection_energy(src_lab: np.ndarray, water_mask: np.ndarray, ppm_f: float) -> Tuple[np.ndarray, float]:
    """Compute smoothed per-column source reflection energy E_col(x) and its 70th-percentile threshold."""
    base_dark = np.percentile(src_lab[water_mask], 25, axis=0).astype(np.float32)
    de_w = np.linalg.norm(src_lab - base_dark[None, None, :], axis=2) * water_mask.astype(np.float32)
    col_cnt = np.maximum(water_mask.sum(axis=0), 1)
    e_raw = (de_w.sum(axis=0) / col_cnt).astype(np.float32)
    sig_x = max(1.0, 2.5 * ppm_f)
    e_col = cv2.GaussianBlur(e_raw[None, :], (0, 0), sigmaX=sig_x, sigmaY=0.5)[0]
    valid_cols = water_mask.sum(axis=0) >= max(4, int(round(3.0 * ppm_f)))
    p70 = float(np.percentile(e_col[valid_cols], 70)) if valid_cols.any() else 0.0
    return e_col, p70


def _split_balanced_staggered_dashes(
    rx0: int,
    rx1: int,
    min_bar_px: int,
    dash_target_px: int,
    max_run_px: int,
    gap_x_px: int,
    row_idx: int,
) -> List[Tuple[int, int]]:
    """Split a horizontal reflection run into balanced, staggered elongated shimmer bars with zero pebble tails."""
    run_len = rx1 - rx0
    if run_len < min_bar_px:
        return []
    if run_len <= max_run_px:
        return [(rx0, rx1)]

    # Choose segment count so EVERY resulting dash meets min_bar_px cleanly (never leaving tiny stubby tails)
    n_seg = max(2, int(round((run_len + gap_x_px) / max(float(dash_target_px + gap_x_px), 1.0))))
    while n_seg > 1 and (run_len - (n_seg - 1) * gap_x_px) < n_seg * min_bar_px:
        n_seg -= 1
    if n_seg <= 1:
        return [(rx0, rx1)]

    avail_len = run_len - (n_seg - 1) * gap_x_px
    base_seg = avail_len / float(n_seg)
    # Alternate mild stagger shift on odd rows while preserving >= min_bar_px on both end dashes
    max_shift = max(0.0, base_seg - float(min_bar_px))
    shift = min(0.22 * base_seg, max_shift) if (row_idx % 2 == 1) else 0.0

    segments: List[Tuple[int, int]] = []
    cur = float(rx0)
    for idx_s in range(n_seg):
        if idx_s == 0:
            seg_w = base_seg - shift
        elif idx_s == n_seg - 1:
            seg_w = float(rx1) - cur
        else:
            seg_w = base_seg
        sx0 = int(round(cur))
        sx1 = int(round(cur + seg_w)) if idx_s < n_seg - 1 else rx1
        if (sx1 - sx0) >= min_bar_px:
            segments.append((sx0, sx1))
        cur += seg_w + float(gap_x_px)
    return segments


def _keep_coherent_shimmer_indices(
    slit_metas: Sequence[Tuple[int, int, int, int, int]],
    e_col: np.ndarray,
    e_col_p70: float,
    water_lab: np.ndarray,
    layer_labs: Sequence[np.ndarray],
    ppm_f: float,
    max_iso_gap_mm: float = 22.0,
) -> List[int]:
    """Prune lone horizontally isolated or unstacked warm outlier bars outside strong (>=P70) reflection columns."""
    n = len(slit_metas)
    if n <= 1:
        # Even a single surviving slit must sit under a verified strong >=P70 reflection column
        if n == 1:
            sx0, sx1, _yc, _ri, _js = slit_metas[0]
            col_e = float(e_col[max(0, sx0) : max(sx0 + 1, sx1)].mean())
            return [0] if col_e >= e_col_p70 else []
        return []

    w_l = float(water_lab[0])
    is_bright_warm = [
        (float(layer_labs[js][0]) > w_l + 22.0 and float(layer_labs[js][2]) > 12.0)
        for _x0, _x1, _yc, _ri, js in slit_metas
    ]

    keep: List[int] = []
    for i, (sx0, sx1, yc, ri, js) in enumerate(slit_metas):
        col_e = float(e_col[max(0, sx0) : max(sx0 + 1, sx1)].mean())
        strong_col = col_e >= e_col_p70
        min_h_gap_mm = 999.0
        n_stack_any = 0
        n_stack_same = 0
        for q, (qx0, qx1, qyc, qri, qjs) in enumerate(slit_metas):
            if q == i:
                continue
            v_gap_mm = abs(yc - qyc) / ppm_f
            if v_gap_mm > 22.0:
                continue
            h_gap_mm = max(0.0, float(max(sx0 - qx1, qx0 - sx1))) / ppm_f
            if h_gap_mm < min_h_gap_mm:
                min_h_gap_mm = h_gap_mm
            if qri != ri and h_gap_mm <= 10.0:
                n_stack_any += 1
                if abs(js - qjs) <= 1 or (is_bright_warm[i] and is_bright_warm[q]):
                    n_stack_same += 1

        # 1) Prune horizontally isolated bar (>22 mm from neighboring slit columns) unless in a verified >=P70 column
        if min_h_gap_mm > max_iso_gap_mm and not strong_col:
            continue
        # 2) Prune lone unstacked bright warm bar sitting over weak/cool water without vertically stacked warm ripples
        if is_bright_warm[i] and n_stack_same == 0 and (not strong_col or min_h_gap_mm > 14.0):
            continue
        # 3) Prune lone single-row outlier in a sub-P70 reflection column
        if n_stack_any == 0 and not strong_col:
            continue
        keep.append(i)
    return keep


def carve_backlit_water_reflection_slits(
    masks_b2f: Sequence[np.ndarray],
    colors_b2f: Sequence[Any],
    source_rgb: np.ndarray,
    water_info: Optional[Dict[str, Any]],
    ppm: float,
    aperture_mask: Optional[np.ndarray] = None,
    min_web_y_mm: float = 1.85,
    min_web_x_mm: float = 2.2,
    keepout_mm: float = 2.4,
    edge_inset_mm: float = 5.0,
    min_gain_de: float = 6.0,
    max_slits: int = 24,
    max_carved_frac: float = 0.28,
    min_slit_len_mm: float = 4.2,
    max_run_mm: float = 20.0,
    style_profile: str = "classic",
    water_paper_finish: Optional[str] = "matte",
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Carve staggered, shadow-well-calibrated horizontal reflection slits into the water sheet to expose deeper layers."""
    out_masks = [np.asarray(m, dtype=bool).copy() for m in masks_b2f]
    n_layers = len(out_masks)
    if n_layers == 0 or not water_info or not water_info.get("is_water", False):
        return out_masks, {"carved_count": 0, "water_layer_idx": -1, "overhang_px": 0, "slits": []}

    H, W = out_masks[0].shape
    ppm_f = max(float(ppm), 1e-3)
    water_mask = np.asarray(water_info.get("water_mask"), dtype=bool)
    if water_mask.shape != (H, W):
        water_mask = cv2.resize(water_mask.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
    water_px = int(water_mask.sum())
    if water_px == 0:
        return out_masks, {"carved_count": 0, "water_layer_idx": -1, "overhang_px": 0, "slits": []}

    # 1. Identify dominant water layer k_water from visible surface ownership
    occ_above = np.zeros((H, W), dtype=bool)
    vis_overlap = np.zeros(n_layers, dtype=np.int64)
    for k in range(n_layers - 1, -1, -1):
        vis_k = out_masks[k] & (~occ_above)
        vis_overlap[k] = int((vis_k & water_mask).sum())
        occ_above |= out_masks[k]

    k_water = int(np.argmax(vis_overlap))
    if vis_overlap[k_water] == 0:
        return out_masks, {"carved_count": 0, "water_layer_idx": -1, "overhang_px": 0, "slits": []}
    if k_water == 0:
        return out_masks, {
            "carved_count": 0,
            "water_layer_idx": 0,
            "overhang_px": 0,
            "fallback_recommended": "pen_ripples",
            "slits": [],
        }

    # 2. Build peel-, foam-, shoreline-, and frame-safe water core (zero foam-over-air guarantee)
    upper_union = np.zeros((H, W), dtype=bool)
    for u in range(k_water + 1, n_layers):
        upper_union |= out_masks[u]

    upper_keepout = (
        cv2.dilate(upper_union.astype(np.uint8), _disk_kernel(keepout_mm * ppm_f)) > 0
        if upper_union.any()
        else np.zeros((H, W), dtype=bool)
    )
    water_core = _padded_edt(water_mask) >= (keepout_mm * ppm_f)
    layer_core = _padded_edt(out_masks[k_water]) >= (keepout_mm * ppm_f)
    frame_ref = (
        np.asarray(aperture_mask, dtype=bool)
        if (aperture_mask is not None and aperture_mask.shape == (H, W))
        else out_masks[0]
    )
    frame_inset = _padded_edt(frame_ref) >= (edge_inset_mm * ppm_f)
    omega_safe = water_core & layer_core & (~upper_keepout) & frame_inset
    if not omega_safe.any():
        return out_masks, {
            "carved_count": 0,
            "water_layer_idx": k_water,
            "overhang_px": 0,
            "reason": "empty_safe_core",
            "slits": [],
        }

    if str(style_profile or "classic").strip().lower() == "contour_relief":
        w_mm = float(W) / ppm_f
        h_mm = float(H) / ppm_f
        host_geom_mm = mask_to_shapely_geom_mm(out_masks[k_water], w_mm, h_mm, simplify_mm=0.18)
        lat = synthesize_contour_lattice_overlay(
            "wave_lattice",
            host_geom_mm,
            region_mask=omega_safe,
            w_mm=w_mm,
            h_mm=h_mm,
            paper_finish=water_paper_finish,
            max_holes=48,
            max_svg_kb=45.0,
        )
        if lat["rings_mm"] and lat["hole_count"] >= 2 and lat["max_pieces"] == 1:
            canvas_u8 = np.zeros((H, W), dtype=np.uint8)
            for poly_rec in lat["rings_mm"]:
                ext_pts = np.rint(np.array(poly_rec["exterior"], dtype=np.float64) * ppm_f).astype(np.int32)
                if len(ext_pts) >= 3:
                    cv2.fillPoly(canvas_u8, [ext_pts], 1)
                for h_ring in poly_rec.get("holes") or []:
                    h_pts = np.rint(np.array(h_ring, dtype=np.float64) * ppm_f).astype(np.int32)
                    if len(h_pts) >= 3:
                        cv2.fillPoly(canvas_u8, [h_pts], 0)
            carved_m = (canvas_u8 > 0) & out_masks[0]
            for u in range(k_water + 1, n_layers):
                carved_m |= out_masks[u]
            n_cc_w = int(cv2.connectedComponents(carved_m.astype(np.uint8), connectivity=8)[0] - 1)
            if n_cc_w == 1 and int((carved_m & (~out_masks[0])).sum()) == 0:
                out_masks[k_water] = carved_m
                return out_masks, {
                    "carved_count": int(lat["hole_count"]),
                    "water_layer_idx": k_water,
                    "overhang_px": 0,
                    "carved_water_frac": round(float((~carved_m & water_mask).sum()) / max(float(water_px), 1.0), 4),
                    "slits": [],
                    "rings_mm": lat["rings_mm"],
                    "texture_op": "wave_lattice",
                }

    # 3. Compute zero-extra-color backlit reflection gain G_refl(x, y, j) across deeper sheets j < k_water
    src_aligned = (
        source_rgb
        if source_rgb.shape[:2] == (H, W)
        else cv2.resize(source_rgb, (W, H), interpolation=cv2.INTER_AREA)
    )
    src_lab = _rgb_to_lab(src_aligned)

    shoreline_y = water_info.get("shoreline_y")
    if shoreline_y is not None:
        sy_arr = np.asarray(shoreline_y, dtype=np.float32)
        if len(sy_arr) != W:
            sy_arr = np.interp(
                np.linspace(0.0, 1.0, W, dtype=np.float32),
                np.linspace(0.0, 1.0, len(sy_arr), dtype=np.float32),
                sy_arr * (H / float(max(water_info["water_mask"].shape[0], 1))),
            ).astype(np.float32)
        yy_idx = np.arange(H, dtype=np.float32)[:, None]
        y_mir = np.clip(np.rint(2.0 * sy_arr[None, :] - yy_idx).astype(np.int32), 0, H - 1)
        xx_idx = np.broadcast_to(np.arange(W, dtype=np.int32)[None, :], (H, W))
        mir_lab = src_lab[y_mir, xx_idx]
        c_eff = np.where(water_mask[:, :, None], 0.80 * src_lab + 0.20 * mir_lab, src_lab)
    else:
        c_eff = src_lab

    layer_labs = [_color_to_lab(c) for c in colors_b2f]
    dE_water = np.linalg.norm(c_eff - layer_labs[k_water][None, None, :], axis=2)

    backing_safe: List[np.ndarray] = []
    gain_stack = np.full((k_water, H, W), -1e6, dtype=np.float32)
    back_margin_px = max(1.0, 1.0 * ppm_f)
    water_lab = layer_labs[k_water]
    for j in range(k_water):
        b_safe = _padded_edt(out_masks[j]) >= back_margin_px
        backing_safe.append(b_safe)
        delta_k = k_water - j
        eff_j_lab = layer_labs[j].copy()
        # Shadow-well optical attenuation: bright sheets recessed behind dark water dim naturally inside foam cavities
        if float(eff_j_lab[0]) > float(water_lab[0]) + 10.0:
            att_l = max(0.58, 0.78 - 0.05 * float(delta_k))
            eff_j_lab[0] *= att_l
            eff_j_lab[1] *= 0.72
            eff_j_lab[2] *= 0.72
        dE_j = np.linalg.norm(c_eff - eff_j_lab[None, None, :], axis=2)
        g_j = dE_water - dE_j - 1.8 * float(delta_k)
        # Gate strictly on real reflection deviation from the water sheet color (prevents slits on flat dark water)
        g_j = np.where(dE_water >= 10.0, g_j, -1e6)
        gain_stack[j] = np.where(b_safe, g_j, -1e6)

    best_j = np.argmax(gain_stack, axis=0).astype(np.int32)
    best_g = np.max(gain_stack, axis=0).astype(np.float32)
    cand_mask = omega_safe & (best_g >= float(min_gain_de))
    if not cand_mask.any():
        return out_masks, {
            "carved_count": 0,
            "water_layer_idx": k_water,
            "overhang_px": 0,
            "reason": "no_positive_reflection_gain",
            "slits": [],
        }

    # 4. Staggered elongated horizontal shimmer-bar extraction (ZERO pebble dots, foreground-tapered)
    e_col, e_col_p70 = _column_reflection_energy(src_lab, water_mask, ppm_f)
    ys_cand = np.where(cand_mask)[0]
    y_min_c, y_max_c = int(ys_cand.min()), int(ys_cand.max())
    y_span_c = max(1.0, float(y_max_c - y_min_c))
    gap_x_px = max(3, int(math.ceil(max(min_web_x_mm, 2.4) * ppm_f)))
    close_1d_px = max(1, int(round(1.6 * ppm_f)))

    candidates: List[Tuple[float, np.ndarray, int, float, int, int, int, int]] = []
    y_cur = y_min_c + int(math.ceil(0.5 * 1.6 * ppm_f))
    row_idx = 0

    while y_cur <= y_max_c:
        probe_r = max(2, int(round(1.2 * ppm_f)))
        ry0 = max(0, y_cur - probe_r)
        ry1 = min(H, y_cur + probe_r + 1)
        band_c = cand_mask[ry0:ry1, :]
        if not band_c.any():
            y_cur += max(2, int(round(1.5 * ppm_f)))
            continue

        # Dominant depth delta_k on this row determines shadow-well slit height & row pitch
        row_js = best_j[ry0:ry1, :][band_c]
        dom_j = int(np.bincount(row_js, minlength=k_water).argmax())
        h_row_mm = _shadow_well_slit_height_mm(k_water - dom_j)
        h_row_px = h_row_mm * ppm_f
        half_h = max(2, int(math.ceil(0.5 * h_row_px)))
        by0, by1 = max(0, y_cur - half_h), min(H, y_cur + half_h + 1)

        # Keep bold wide shimmers in upper/mid lake and taper smoothly toward the foreground rim
        y_frac = float(np.clip((y_cur - y_min_c) / y_span_c, 0.0, 1.0))
        fg_taper = float(np.clip((y_frac - 0.48) / 0.52, 0.0, 1.0))
        row_min_bar_mm = max(float(min_slit_len_mm), 3.6 * h_row_mm, 7.5)
        row_min_bar_px = max(6, int(math.ceil(row_min_bar_mm * ppm_f)))
        taper_target_mm = max(row_min_bar_mm + 1.8, 14.5 - 3.0 * fg_taper)
        dash_target_px = int(round(taper_target_mm * ppm_f))
        row_max_run_mm = max(row_min_bar_mm + 2.5, float(max_run_mm) * (1.0 - 0.32 * fg_taper))
        row_max_run_px = max(row_min_bar_px + 4, int(round(row_max_run_mm * ppm_f)))

        col_hit = cand_mask[by0:by1, :].mean(axis=0) >= 0.35
        # Smooth tiny <1.6mm horizontal noise gaps inside a continuous reflection shimmer
        k1d = np.ones((1, 2 * close_1d_px + 1), dtype=np.uint8)
        col_smooth = cv2.morphologyEx(col_hit.astype(np.uint8)[None, :], cv2.MORPH_CLOSE, k1d)[0] > 0

        # Extract unified 1D runs so golden window & apricot sky shimmer columns stay color-coherent
        padded = np.concatenate([[False], col_smooth, [False]])
        edges = np.diff(padded.astype(np.int8))
        run_starts = np.where(edges == 1)[0]
        run_ends = np.where(edges == -1)[0]

        for rx0, rx1 in zip(run_starts.tolist(), run_ends.tolist()):
            run_len = rx1 - rx0
            # Drop short stubby pebble runs outright (never stretch a small pebble dot into a fake bar)
            if run_len < int(round(5.8 * ppm_f)):
                continue
            if run_len < row_min_bar_px:
                segments = [(rx0, rx1)]
            else:
                segments = _split_balanced_staggered_dashes(
                    rx0, rx1, row_min_bar_px, dash_target_px, row_max_run_px, gap_x_px, row_idx
                )

            run_cands: List[Tuple[float, np.ndarray, int, float, int, int, int, int]] = []
            for sx0, sx1 in segments:
                sub_c = cand_mask[by0:by1, sx0:sx1]
                if not sub_c.any():
                    continue
                # Weighted mode of target deeper backing layer j* inside this dash
                w_js = best_j[by0:by1, sx0:sx1][sub_c]
                w_gs = np.maximum(0.0, best_g[by0:by1, sx0:sx1][sub_c])
                j_scores = np.bincount(w_js, weights=w_gs, minlength=k_water)
                j_star = int(np.argmax(j_scores))
                delta_k = k_water - j_star
                h_mm = _shadow_well_slit_height_mm(delta_k)

                # Strict elongated shimmer-bar floor: w_slit >= max(3.6 * h_slit, 7.5 mm) -> ZERO round pebble dots!
                # Allow gentle (<=2.2 mm) inward widening ONLY inside verified strong (>=P70) columns with >=65% signal
                req_bar_mm = max(float(min_slit_len_mm), 3.6 * h_mm, 7.5)
                req_bar_px = max(6, int(math.ceil(req_bar_mm * ppm_f)))
                span_options: List[Tuple[int, int]] = []
                was_widened = (sx1 - sx0) < req_bar_px
                if not was_widened:
                    span_options.append((sx0, sx1))
                else:
                    need_px = req_bar_px - (sx1 - sx0)
                    col_e_seg = float(e_col[max(0, sx0) : max(sx0 + 1, sx1)].mean())
                    if col_e_seg < e_col_p70 or (float(need_px) / ppm_f) > 2.2:
                        continue
                    c_sym0 = max(0, sx0 - (need_px // 2))
                    span_options.append((c_sym0, min(W - 1, c_sym0 + req_bar_px)))
                    span_options.append((sx0, min(W - 1, sx0 + req_bar_px)))
                    span_options.append((max(0, sx1 - req_bar_px), sx1))

                pill = None
                fx0, fx1 = sx0, sx1
                for tx0, tx1 in span_options:
                    if (tx1 - tx0) < req_bar_px:
                        continue
                    cand_pill = _stamp_horizontal_pill((H, W), y_cur, tx0, tx1, h_mm * ppm_f)
                    if not cand_pill.any():
                        continue
                    if (cand_pill & (~omega_safe)).any() or (cand_pill & (~backing_safe[j_star])).any():
                        continue
                    if was_widened and float(cand_mask[cand_pill].mean()) < 0.65:
                        continue
                    ys_p, xs_p = np.where(cand_pill)
                    act_w_mm = float(xs_p.max() - xs_p.min() + 1) / ppm_f
                    act_h_mm = float(ys_p.max() - ys_p.min() + 1) / ppm_f
                    if act_w_mm >= max(3.6 * h_mm, 7.5) and (act_w_mm / max(act_h_mm, 0.5)) >= 3.45:
                        pill = cand_pill
                        fx0, fx1 = tx0, tx1
                        break
                if pill is None:
                    continue
                score = float(np.maximum(0.0, best_g[pill]).sum())
                if score <= 0.0:
                    continue
                # Boost ranking slightly for bars sitting inside verified >=P70 upper reflection columns
                col_e_bar = float(e_col[max(0, fx0) : max(fx0 + 1, fx1)].mean())
                if col_e_bar >= e_col_p70:
                    score *= 1.35
                run_cands.append((score, pill, j_star, h_mm, row_idx, fx0, fx1, y_cur))

            if len(run_cands) > 1:
                run_total = sum(rc[0] for rc in run_cands)
                for rc in run_cands:
                    blended = 0.65 * rc[0] + 0.35 * run_total
                    candidates.append((blended, rc[1], rc[2], rc[3], rc[4], rc[5], rc[6], rc[7]))
            else:
                candidates.extend(run_cands)

        y_cur += int(math.ceil((h_row_mm + max(min_web_y_mm, 1.85)) * ppm_f))
        row_idx += 1

    # 4b. Pre-commit column-coherence filter (drops lone disconnected outlier bars over dark non-reflective water)
    if candidates:
        pre_metas = [(c[5], c[6], c[7], c[4], c[2]) for c in candidates]
        keep_pre = _keep_coherent_shimmer_indices(pre_metas, e_col, e_col_p70, water_lab, layer_labs, ppm_f)
        candidates = [candidates[idx_k] for idx_k in keep_pre]

    # 5. Atomic peel-safe, single-CC, zero-overhang multi-layer commit (highest gain first)
    candidates.sort(key=lambda item: item[0], reverse=True)
    min_web_px = max(min_web_y_mm, 1.85) * ppm_f
    min_web_x_px = max(min_web_x_mm, 2.2) * ppm_f
    k_open_peel = _disk_kernel(0.84 * ppm_f)
    max_carved_px = int(round(max_carved_frac * water_px))
    carved_px = 0
    committed_slits: List[Dict[str, Any]] = []
    committed_records: List[Tuple[np.ndarray, int, Dict[str, Any]]] = []
    committed_by_row: Dict[int, List[Tuple[int, int]]] = {}

    # Snapshot pre-carve masks so post-commit outlier pruning can rebuild cleanly if any lone bar survives
    base_masks_snap = [m.copy() for m in out_masks]
    edt_cache: Dict[int, np.ndarray] = {}

    for score, pill, j_star, h_mm, r_idx, sx0, sx1, y_c in candidates:
        if len(committed_slits) >= int(max_slits):
            break
        p_area = int(pill.sum())
        if carved_px + p_area > max_carved_px:
            continue
        # Enforce horizontal web floor (>=2.2 mm) between slits on the same row
        if any(not (sx1 + min_web_x_px <= ex0 or sx0 >= ex1 + min_web_x_px) for ex0, ex1 in committed_by_row.get(r_idx, ())):
            continue
        # Zero-overhang proof check: strictly inside M_0, M_{j*}, and >=keepout_mm away from upper sheets
        if (pill & (~out_masks[0])).any() or (pill & (~out_masks[j_star])).any() or (pill & upper_keepout).any():
            continue

        trials: Dict[int, np.ndarray] = {}
        all_ok = True
        for m in range(j_star + 1, k_water + 1):
            if m not in edt_cache:
                edt_cache[m] = _padded_edt(out_masks[m])
            if float(edt_cache[m][pill].min()) < min_web_px:
                all_ok = False
                break
            trial_m = out_masks[m] & (~pill)
            if not _is_peel_safe_single_cc(trial_m, ppm_f, k_open_peel):
                all_ok = False
                break
            trials[m] = trial_m

        if not all_ok:
            continue

        for m, trial_m in trials.items():
            out_masks[m] = trial_m
            edt_cache.pop(m, None)
        carved_px += p_area
        committed_by_row.setdefault(r_idx, []).append((sx0, sx1))
        meta_row = {
            "row_idx": int(r_idx),
            "y_c": int(y_c),
            "x0": int(sx0),
            "x1": int(sx1),
            "target_layer": int(j_star),
            "delta_k": int(k_water - j_star),
            "height_mm": round(float(h_mm), 2),
            "length_mm": round(float(sx1 - sx0) / ppm_f, 2),
            "gain_sum": round(float(score), 1),
        }
        committed_slits.append(meta_row)
        committed_records.append((pill, j_star, meta_row))

    # 5b. Post-commit coherence verification: drop any slit left stranded by neighbor peel rejections
    if committed_records:
        post_metas = [(rec[2]["x0"], rec[2]["x1"], rec[2]["y_c"], rec[2]["row_idx"], rec[1]) for rec in committed_records]
        keep_post = _keep_coherent_shimmer_indices(post_metas, e_col, e_col_p70, water_lab, layer_labs, ppm_f)
        if len(keep_post) < len(committed_records):
            out_masks = [m.copy() for m in base_masks_snap]
            new_slits: List[Dict[str, Any]] = []
            carved_px = 0
            for idx_p in keep_post:
                pill_p, js_p, meta_p = committed_records[idx_p]
                for m in range(js_p + 1, k_water + 1):
                    out_masks[m] = out_masks[m] & (~pill_p)
                carved_px += int(pill_p.sum())
                new_slits.append(meta_p)
            committed_slits = new_slits

    # Post-commit zero-overhang audit across all upper sheets (must be strictly 0)
    overhang_px = 0
    for u in range(k_water + 1, n_layers):
        overhang_px += int((out_masks[u] & (~out_masks[k_water])).sum())

    return out_masks, {
        "carved_count": len(committed_slits),
        "water_layer_idx": k_water,
        "overhang_px": int(overhang_px),
        "carved_water_frac": round(float(carved_px) / max(float(water_px), 1.0), 4),
        "slits": committed_slits,
    }
