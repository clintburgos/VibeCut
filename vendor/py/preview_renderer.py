"""Pure 2.5D cardstock and backlit LED shadowbox preview renderers isolated from certification/decomposition."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


def _hex_to_rgb(h: str) -> Tuple[int, int, int]:
    hs = str(h).strip().lstrip("#")
    if len(hs) == 3:
        hs = "".join(c * 2 for c in hs)
    return int(hs[0:2], 16), int(hs[2:4], 16), int(hs[4:6], 16)


def _palette_same_swatch_lut(colors_hex: Sequence[str], de_thresh: float = 3.0) -> np.ndarray:
    """Return NxN boolean matrix marking palette pairs with perceptual CIE76 dE < de_thresh."""
    n = len(colors_hex)
    if n == 0:
        return np.zeros((0, 0), dtype=bool)
    rgbs = np.array([_hex_to_rgb(c) for c in colors_hex], dtype=np.uint8).reshape(n, 1, 3)
    labs = cv2.cvtColor(rgbs, cv2.COLOR_RGB2Lab).reshape(n, 3).astype(np.float32)
    labs[:, 0] *= 100.0 / 255.0
    labs[:, 1:] -= 128.0
    diff = labs[:, None, :] - labs[None, :, :]
    de = np.sqrt(np.sum(diff * diff, axis=-1))
    return de < float(de_thresh)


def _chaikin_preserve_corners(
    pts: np.ndarray,
    iters: int = 3,
    cos_thresh: float = -0.25,
    min_corner_edge: float = 0.0,
) -> np.ndarray:
    """Subdivide obtuse contour vertices into smooth curves while preserving genuine sharp corners."""
    p = pts.astype(np.float32)
    if len(p) < 3:
        return p
    if min_corner_edge > 0.0:
        prev_p = np.roll(p, 1, axis=0)
        next_p = np.roll(p, -1, axis=0)
        e1 = np.linalg.norm(prev_p - p, axis=1)
        e2 = np.linalg.norm(next_p - p, axis=1)
        v1 = (prev_p - p) / (e1[:, None] + 1e-6)
        v2 = (next_p - p) / (e2[:, None] + 1e-6)
        cos_a = np.sum(v1 * v2, axis=1)
        pinned = (cos_a >= cos_thresh) & (np.minimum(e1, e2) >= float(min_corner_edge))
        for _ in range(iters):
            prev_p = np.roll(p, 1, axis=0)
            next_p = np.roll(p, -1, axis=0)
            out_p = []
            out_pin = []
            for i in range(len(p)):
                if not pinned[i]:
                    out_p.append(0.75 * p[i] + 0.25 * prev_p[i])
                    out_pin.append(False)
                    out_p.append(0.75 * p[i] + 0.25 * next_p[i])
                    out_pin.append(False)
                else:
                    out_p.append(p[i])
                    out_pin.append(True)
            p = np.asarray(out_p, dtype=np.float32)
            pinned = np.asarray(out_pin, dtype=bool)
        return p
    for _ in range(iters):
        prev_p = np.roll(p, 1, axis=0)
        next_p = np.roll(p, -1, axis=0)
        v1 = prev_p - p
        v2 = next_p - p
        n1 = np.linalg.norm(v1, axis=1, keepdims=True) + 1e-6
        n2 = np.linalg.norm(v2, axis=1, keepdims=True) + 1e-6
        cos_a = np.sum((v1 / n1) * (v2 / n2), axis=1)
        is_smooth = cos_a < cos_thresh
        out = []
        for i in range(len(p)):
            if is_smooth[i]:
                out.append(0.75 * p[i] + 0.25 * prev_p[i])
                out.append(0.75 * p[i] + 0.25 * next_p[i])
            else:
                out.append(p[i])
        p = np.asarray(out, dtype=np.float32)
    return p


def _offset_poly_subpx(pts: np.ndarray, offset: float) -> np.ndarray:
    """Offset closed polygon symmetrically along vertex normals by `offset` subpixels."""
    if abs(offset) < 1e-6 or len(pts) < 3:
        return pts
    x, y = pts[:, 0], pts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    orient = 1.0 if area2 >= 0 else -1.0
    prev_p = np.roll(pts, 1, axis=0)
    next_p = np.roll(pts, -1, axis=0)
    e1 = pts - prev_p
    e2 = next_p - pts
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True) + 1e-6
    e2 /= np.linalg.norm(e2, axis=1, keepdims=True) + 1e-6
    n1 = np.stack([orient * e1[:, 1], -orient * e1[:, 0]], axis=1)
    n2 = np.stack([orient * e2[:, 1], -orient * e2[:, 0]], axis=1)
    nb = n1 + n2
    nb_len = np.linalg.norm(nb, axis=1, keepdims=True) + 1e-6
    cos_h = np.clip(np.sum(n1 * (nb / nb_len), axis=1, keepdims=True), 0.5, 1.0)
    return pts + (offset / cos_h) * (nb / nb_len)


def _smooth_mask_alpha(mask_u8: np.ndarray) -> np.ndarray:
    """Convert a 1-bit raster mask to staircase-free 2x supersampled anti-aliased coverage in [0, 1]."""
    H, W = mask_u8.shape
    if not np.any(mask_u8):
        return np.zeros((H, W), dtype=np.float32)
    if np.all(mask_u8):
        return np.ones((H, W), dtype=np.float32)
    pad = 4
    mp = cv2.copyMakeBorder(mask_u8, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    mp = cv2.copyMakeBorder(mp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    Hp, Wp = mp.shape
    up2 = cv2.resize(mp, (Wp * 2, Hp * 2), interpolation=cv2.INTER_NEAREST)
    contours, hier = cv2.findContours(up2, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if hier is None or len(contours) == 0:
        return mask_u8.astype(np.float32)
    hier = hier[0]
    depths = [0] * len(contours)
    for idx in range(len(contours)):
        d = 0
        par = hier[idx][3]
        while par != -1:
            d += 1
            par = hier[par][3]
        depths[idx] = d
    canvas = np.zeros((Hp * 2, Wp * 2), dtype=np.uint8)
    for d in range(max(depths) + 1):
        is_fg = (d % 2 == 0)
        val = 255 if is_fg else 0
        # Hole contours trace surrounding FG pixels (1 subpx outside hole); contract inward by 0.5 subpx for zero-bias AA
        offset = 0.0 if is_fg else -0.5
        polys = []
        for idx, cnt in enumerate(contours):
            if depths[idx] != d:
                continue
            pts = cnt[:, 0, :].astype(np.float32)
            if len(pts) < 4:
                polys.append(np.round(pts * 16.0).astype(np.int32))
                continue
            perim = float(cv2.arcLength(pts, True))
            if perim < 240.0:
                eps = min(1.45, max(0.40, 0.0105 * perim))
                approx = cv2.approxPolyDP(pts, epsilon=eps, closed=True)[:, 0, :]
                if len(approx) >= 3:
                    # On compact organic cutouts (botanical petals, rosettes, eyes, stars), scale min_corner_edge
                    # proportionally to perimeter and restrict pinning to crisp <=93 deg straight-wall corners so
                    # delicate curved leaves stay silky-smooth instead of flattening into polygons/hexagons.
                    min_edge = max(14.0, 0.21 * perim)
                    sm = _chaikin_preserve_corners(approx, iters=3, cos_thresh=-0.05, min_corner_edge=min_edge)
                    sm = _offset_poly_subpx(sm, offset=offset)
                else:
                    sm = pts
            else:
                approx = cv2.approxPolyDP(pts, epsilon=1.95, closed=True)[:, 0, :]
                if len(approx) >= 3:
                    sm = _chaikin_preserve_corners(approx, iters=3, cos_thresh=-0.25)
                    sm = _offset_poly_subpx(sm, offset=offset)
                else:
                    sm = pts
            polys.append(np.round(sm * 16.0).astype(np.int32))
        if polys:
            cv2.fillPoly(canvas, polys, val, lineType=cv2.LINE_AA, shift=4)
    off = (pad + 1) * 2
    crop = canvas[off:off + H * 2, off:off + W * 2]
    return cv2.resize(crop.astype(np.float32) / 255.0, (W, H), interpolation=cv2.INTER_AREA)


def render_25d_cardstock_v8(
    layer_masks: Sequence[np.ndarray],
    colors_hex: Sequence[str],
    bondings: Sequence[str],
    px_per_mm: float,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    include_pen: bool = True,
    bg_rgb: Tuple[int, int, int] = (242, 239, 232),
    add_grain: bool = True,
    spacer_layers_list: Optional[Sequence[int]] = None,
    z_mm_list: Optional[Sequence[float]] = None,
    finishes_list: Optional[Sequence[str]] = None,
) -> np.ndarray:
    """Render physically shaded 2.5D cardstock relief with supersampled smooth edges and host-plane Joy Pen strokes."""
    n_layers = len(layer_masks)
    z_sorted: Optional[List[float]] = None
    finishes_sorted: Optional[List[str]] = (
        [str(f or "matte").strip().lower() for f in finishes_list]
        if finishes_list is not None and len(finishes_list) == n_layers
        else None
    )
    orig_to_sorted = {i: i for i in range(n_layers)}
    if z_mm_list is not None and len(z_mm_list) == n_layers:
        order = sorted(range(n_layers), key=lambda idx: (float(z_mm_list[idx]), idx))
        orig_to_sorted = {orig_i: new_i for new_i, orig_i in enumerate(order)}
        layer_masks = [layer_masks[i] for i in order]
        colors_hex = [colors_hex[i] for i in order]
        bondings = [bondings[i] for i in order]
        if spacer_layers_list is not None and len(spacer_layers_list) == n_layers:
            spacer_layers_list = [spacer_layers_list[i] for i in order]
        if finishes_sorted is not None:
            finishes_sorted = [finishes_sorted[i] for i in order]
        z_sorted = [float(z_mm_list[i]) for i in order]

    H, W = layer_masks[0].shape
    canvas = np.zeros((H, W, 3), dtype=np.float32)
    canvas[:, :] = np.array(bg_rgb, dtype=np.float32)
    base_albedo = canvas.copy()
    rng = np.random.default_rng(42)
    grain = rng.normal(0.0, 1.8, (H, W, 1)).astype(np.float32) if add_grain else 0.0

    pen_by_host: Dict[int, List[Dict[str, Any]]] = {}
    if include_pen and pen_draw_paths:
        for pgrp in pen_draw_paths:
            raw_hidx = int(pgrp.get("host_layer_idx", n_layers - 1))
            hidx = orig_to_sorted.get(raw_hidx, raw_hidx)
            pen_by_host.setdefault(hidx, []).append(pgrp)

    # Precompute supersampled smoothed coverage per layer so top_id & occlusion match actual AA boundaries
    # (eliminates dark charcoal holes and 1px staircase borders when sharp corners pull inward under smoothing).
    alpha_layers: List[Optional[np.ndarray]] = [None] * n_layers
    top_id = np.full((H, W), -1, dtype=np.int32)
    for li, (m, bond) in enumerate(zip(layer_masks, bondings)):
        if bond != "ACETATE_GLUE":
            m_u8_pre = (m > 0).astype(np.uint8)
            if np.any(m_u8_pre):
                a_li = _smooth_mask_alpha(m_u8_pre)
                alpha_layers[li] = a_li
                top_id[a_li >= 0.5] = li
    rem_above: List[Optional[np.ndarray]] = [None] * n_layers
    rem_t = np.ones((H, W), dtype=np.float32)
    for li in range(n_layers - 1, -1, -1):
        rem_above[li] = rem_t.copy()
        a_li = alpha_layers[li]
        if a_li is not None:
            rem_t = rem_t * (1.0 - a_li)
    same_color_lut = _palette_same_swatch_lut(colors_hex, de_thresh=3.0)
    is_multicolor = bool(np.any(~same_color_lut))
    # Precompute smooth local visible channel width (mm) so narrow recessed cutouts avoid double-shadow crushing
    # without introducing any hard step discontinuity across the narrow-to-open transition.
    vis_width_mm = np.full((H, W), 99.0, dtype=np.float32)
    ppm_safe = max(float(px_per_mm), 1e-6)
    r_open_px = max(1, int(round(2.25 * ppm_safe)))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open_px + 1, 2 * r_open_px + 1))
    vw_sig = max(1.0, 0.9 * ppm_safe)
    for li, bond in enumerate(bondings):
        if bond == "ACETATE_GLUE":
            continue
        vis_li = (top_id == li).astype(np.uint8)
        if np.any(vis_li):
            edt_mm = cv2.distanceTransform(vis_li, cv2.DIST_L2, 5) / ppm_safe
            vw_li = 2.0 * cv2.dilate(edt_mm, k_open)
            m_f = vis_li.astype(np.float32)
            vw_num = cv2.GaussianBlur(vw_li * m_f, (0, 0), sigmaX=vw_sig)
            vw_den = cv2.GaussianBlur(m_f, (0, 0), sigmaX=vw_sig)
            vw_sm = np.where(vw_den > 1e-4, vw_num / np.maximum(vw_den, 1e-4), vw_li)
            vis_width_mm[vis_li > 0] = vw_sm[vis_li > 0]
    t_lin = np.clip((vis_width_mm - 1.5) / 4.0, 0.0, 1.0)
    narrow_t = t_lin * t_lin * (3.0 - 2.0 * t_lin)  # C^1 smoothstep in [0, 1] across 1.5..5.5 mm
    is_narrow_vis = vis_width_mm < 5.5
    cur_top_id = np.full((H, W), -1, dtype=np.int32)
    cur_z = np.zeros((H, W), dtype=np.float32)
    sh_acc = np.zeros((H, W), dtype=np.float32)
    k3 = np.ones((3, 3), np.uint8)
    k5 = np.ones((5, 5), np.uint8)

    for li, (m, col, bond) in enumerate(zip(layer_masks, colors_hex, bondings)):
        m_u8 = (m > 0).astype(np.uint8)
        if not np.any(m_u8):
            continue
        if bond == "ACETATE_GLUE":
            yy, xx = np.mgrid[0:H, 0:W]
            sheen = np.exp(-(((xx - yy * 0.85 - W * 0.15) / (W * 0.14)) ** 2)) * 0.22
            alpha_a = (0.07 + sheen)[..., None] * m_u8[..., None]
            canvas = canvas * (1.0 - alpha_a) + 255.0 * alpha_a
            continue

        alpha_full = alpha_layers[li]
        if alpha_full is None:
            continue
        in_sm = alpha_full >= 0.5
        same_swatch_under = (cur_top_id >= 0) & same_color_lut[li, np.maximum(0, cur_top_id)]

        if bond in ("BASE", "BASE_SHEET"):
            dx = int(round(1.0 * px_per_mm))
            dy = int(round(1.3 * px_per_mm))
            blur_r = max(3, int(round(1.6 * px_per_mm)))
            alpha_s = 0.22
        elif bond == "SHAKER_WALL_2X":
            dx = int(round(2.4 * px_per_mm))
            dy = int(round(3.0 * px_per_mm))
            blur_r = max(5, int(round(2.6 * px_per_mm)))
            alpha_s = 0.36
        elif bond == "FOAM_TAPE":
            sp = max(1, int(spacer_layers_list[li])) if (spacer_layers_list is not None and li < len(spacer_layers_list)) else 1
            eff_sp = float(sp)
            if z_sorted is not None:
                z_cur = z_sorted[li]
                under_m = in_sm & (cur_top_id >= 0)
                if np.any(under_m):
                    dz_under = z_cur - float(np.percentile(cur_z[under_m], 95))
                    if dz_under > 0.05:
                        eff_sp = max(eff_sp, min(6.0, max(1.0, (dz_under - 0.25) / 0.80)))
            z_sc = min(1.55, 1.0 + 0.14 * min(eff_sp - 1.0, 5.0))
            dx = int(round(1.35 * z_sc * px_per_mm))
            dy = int(round(1.70 * z_sc * px_per_mm))
            blur_r = max(3, int(round(1.65 * z_sc * px_per_mm)))
            alpha_s = min(0.36, 0.28 + 0.015 * min(eff_sp - 1.0, 5.0))
        else:
            # Flush FLAT_GLUE / ADHESIVE_SHEET 80 lb (~0.27mm) cardstock step shadow under 35 deg gallery raking light
            dx = max(2, int(round(0.42 * px_per_mm)))
            dy = max(2, int(round(0.54 * px_per_mm)))
            blur_r = max(2, int(round(0.55 * px_per_mm)))
            alpha_s = 0.16

        ksize = blur_r * 2 + 1
        M_shift = np.float32([[1, 0, dx], [0, 1, dy]])
        sh = cv2.warpAffine(alpha_full, M_shift, (W, H), borderValue=0)
        sh = cv2.GaussianBlur(sh, (ksize, ksize), 0)
        sh_cav: Optional[np.ndarray] = None
        alpha_cav = 0.0
        if z_sorted is not None:
            # Physically impossible for a sheet at z_cur to cast an upward shadow onto a coplanar/higher surface
            z_cur = z_sorted[li]
            dz_recv = np.maximum(0.0, z_cur - cur_z)
            coplanar_or_higher = (cur_top_id >= 0) & (dz_recv <= 0.05)
            if np.any(coplanar_or_higher):
                sh = np.where(coplanar_or_higher, 0.0, sh)
            if bond == "FOAM_TAPE":
                sub_step = (cur_top_id >= 0) & (dz_recv > 0.05) & (dz_recv < 0.90)
                if np.any(sub_step):
                    sh = np.where(sub_step, sh * np.clip(dz_recv / 1.05, 0.22, 1.0), sh)
            elif bond not in ("BASE", "BASE_SHEET", "SHAKER_WALL_2X"):
                # Flush-laminated sheet overhanging an elevated FOAM_SPACER air-gap cavity below casts physical depth shadow
                deep_drop = (cur_top_id >= 0) & (dz_recv > 0.65)
                if np.any(deep_drop):
                    max_dz = float(dz_recv[deep_drop].max())
                    z_sc_c = min(1.45, 0.85 + 0.16 * min(max_dz / 0.80, 4.0))
                    dx_c = max(2, int(round(1.20 * z_sc_c * px_per_mm)))
                    dy_c = max(2, int(round(1.52 * z_sc_c * px_per_mm)))
                    blur_c = max(3, int(round(1.50 * z_sc_c * px_per_mm)))
                    ksize_c = blur_c * 2 + 1
                    M_cav = np.float32([[1, 0, dx_c], [0, 1, dy_c]])
                    raw_cav = cv2.GaussianBlur(cv2.warpAffine(alpha_full, M_cav, (W, H), borderValue=0), (ksize_c, ksize_c), 0)
                    cav_weight = np.where(deep_drop, np.clip((dz_recv - 0.60) / 1.60, 0.0, 1.0), 0.0).astype(np.float32)
                    sh_cav = raw_cav * cav_weight
                    alpha_cav = 0.24
        if is_multicolor:
            # Suppress ghostly seam shadows whenever the visible casting sheet (final top_id) and receiving sheet
            # (cur_top_id) share the same swatch color (dE < 3.0), including occluded coincident intermediate sheets.
            caster_id = np.where(in_sm & (top_id >= li), top_id, np.where(in_sm, li, -1))
            caster_sh = cv2.warpAffine(
                caster_id.astype(np.float32), M_shift, (W, H), flags=cv2.INTER_NEAREST, borderValue=-1
            ).astype(np.int32)
            same_seam = (
                (cur_top_id >= 0)
                & (
                    ((caster_sh >= 0) & same_color_lut[np.maximum(0, caster_sh), np.maximum(0, cur_top_id)])
                    | same_swatch_under
                )
            )
            if np.any(same_seam):
                # Dilate slightly so Gaussian shadow penumbra over identical-swatch pixels also vanishes cleanly
                same_zone = cv2.dilate(same_seam.astype(np.uint8), k5)
                same_soft = cv2.GaussianBlur(same_zone.astype(np.float32), (ksize, ksize), 0)
                sh = sh * np.clip(1.0 - same_soft, 0.0, 1.0)
                if sh_cav is not None:
                    sh_cav = sh_cav * np.clip(1.0 - same_soft, 0.0, 1.0)
        eff_sh_total = alpha_s * sh + (alpha_cav * sh_cav if sh_cav is not None else 0.0)
        in_recess = (cur_top_id >= 0) & (top_id == cur_top_id)
        narrow_recess = in_recess & is_narrow_vis
        if np.any(narrow_recess):
            max_sh = np.where(narrow_recess, 0.24 + 0.32 * (narrow_t ** 1.4), 0.56)
            d_sh = eff_sh_total * np.where(narrow_recess, 0.74 + 0.26 * narrow_t, 1.0)
            rem = np.clip(1.0 - sh_acc / np.maximum(max_sh, 1e-4), 0.0, 1.0)
            damped = np.minimum(d_sh * rem, np.maximum(0.0, max_sh - sh_acc))
            eff_d = np.where(narrow_recess, (1.0 - narrow_t) * damped + narrow_t * d_sh, d_sh)
            sh_acc = np.clip(sh_acc + eff_d, 0.0, 0.56)
            shaded = canvas * (1.0 - eff_d[..., None])
            canvas = np.maximum(shaded, base_albedo * (1.0 - max_sh[..., None]))
        else:
            d_sh = eff_sh_total
            sh_acc = np.clip(sh_acc + d_sh, 0.0, 0.56)
            shaded = canvas * (1.0 - d_sh[..., None])
            canvas = np.maximum(shaded, base_albedo * 0.44)

        vis_u8 = (top_id == li).astype(np.uint8)
        rem_li = rem_above[li]
        solid_support = (alpha_full >= 0.85) & (rem_li > 0.002) if rem_li is not None else np.zeros((H, W), dtype=bool)
        has_vis = bool(np.any(vis_u8))
        if has_vis or np.any(solid_support):
            rgb = np.array(_hex_to_rgb(col), dtype=np.float32)
            layer_col = np.clip(rgb[None, None, :] + grain, 0, 255)
            layer_fin = finishes_sorted[li] if finishes_sorted is not None else "matte"
            if layer_fin == "glitter":
                glit_rng = np.random.default_rng(7919 + li)
                u_spark = glit_rng.random((H, W, 1), dtype=np.float32)
                flake_var = glit_rng.normal(0.0, 5.5, (H, W, 1)).astype(np.float32)
                sparkle = np.where(u_spark > 0.985, 22.0 + (u_spark - 0.985) / 0.015 * 42.0, 0.0)
                glit_rgb = np.where(
                    u_spark > 0.994,
                    np.minimum(255.0, rgb[None, None, :] * 0.55 + 145.0),
                    layer_col + flake_var + sparkle,
                )
                layer_col = np.clip(glit_rgb, 0, 255)
            elif layer_fin == "shimmer":
                yy_s, xx_s = np.mgrid[0:H, 0:W]
                diag = (xx_s * 0.72 + yy_s * 0.69) / max(1.0, float(max(H, W)))
                sheen_band = (np.sin(diag * 7.5 + li * 0.8) * 5.5 + 2.5).astype(np.float32)[..., None]
                sh_rng = np.random.default_rng(9013 + li)
                u_pearl = sh_rng.random((H, W, 1), dtype=np.float32)
                pearl = np.where(u_pearl > 0.992, 14.0, 0.0)
                layer_col = np.clip(layer_col + sheen_band + pearl, 0, 255)
            elif layer_fin == "foil":
                yy_s, xx_s = np.mgrid[0:H, 0:W]
                diag = (xx_s * 0.80 - yy_s * 0.60) / max(1.0, float(max(H, W)))
                foil_band = (np.exp(-((diag - 0.25) / 0.22) ** 2) * 26.0 - 4.0).astype(np.float32)[..., None]
                layer_col = np.clip(layer_col + foil_band, 0, 255)
            near_vis = (cv2.dilate(vis_u8, k5) > 0) if has_vis else np.zeros((H, W), dtype=bool)
            alpha_m = np.where(near_vis | solid_support, alpha_full, 0.0)[..., None]
            # Smooth anti-aliased directional top-left bevel highlight (strictly suppressed over same-swatch seams)
            gx = cv2.Sobel(alpha_full, cv2.CV_32F, 1, 0, ksize=3) * 0.25
            gy = cv2.Sobel(alpha_full, cv2.CV_32F, 0, 1, ksize=3) * 0.25
            dir_bevel = np.clip((gx + gy) * 0.55, 0.0, 1.0) * alpha_full
            if np.any(same_swatch_under):
                same_dil = cv2.dilate(same_swatch_under.astype(np.uint8), k5) > 0
                dir_bevel = np.where(same_dil, 0.0, dir_bevel)
            layer_lit = np.clip(layer_col + dir_bevel[..., None] * (layer_col * 0.075 + 9.5), 0, 255)
            canvas = canvas * (1.0 - alpha_m) + layer_lit * alpha_m
            base_albedo = base_albedo * (1.0 - alpha_m) + layer_col * alpha_m
            sh_acc = sh_acc * (1.0 - alpha_m[..., 0])
            cur_top_id[alpha_m[..., 0] >= 0.5] = li
        if z_sorted is not None:
            cur_z[in_sm] = z_sorted[li]

        if li in pen_by_host:
            out_tmp = np.clip(canvas, 0, 255).astype(np.uint8)
            for pgrp in pen_by_host[li]:
                rgb_p = _hex_to_rgb(pgrp.get("color", "#3B251E"))
                w_mm_p = float(pgrp.get("width_mm", 0.90))
                if w_mm_p <= 0.35:
                    thick = max(1, int(w_mm_p * px_per_mm * 0.85))
                else:
                    thick = max(2, int(round(w_mm_p * px_per_mm)))
                for pl in pgrp.get("polylines_px", []):
                    if len(pl) < 2:
                        continue
                    pts_i = np.array([[int(round(x)), int(round(y))] for (x, y) in pl], dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(out_tmp, [pts_i], isClosed=False, color=rgb_p, thickness=thick, lineType=cv2.LINE_AA)
            canvas = out_tmp.astype(np.float32)
            base_albedo = np.minimum(base_albedo, canvas)

    return np.clip(canvas, 0, 255).astype(np.uint8)


def render_led_backlight_v2(
    masks_b2f: Sequence[np.ndarray],
    ppm: float,
    led_rgb: Tuple[int, int, int] = (255, 212, 138),
    alpha_per_sheet: float = 0.28,
) -> np.ndarray:
    """Propagate backlit Beer-Lambert radiance with supersampled silhouettes and deep 3D shadowbox relief."""
    H, W = masks_b2f[0].shape
    led_vec = np.array(led_rgb, dtype=np.float32)
    light = np.ones((H, W, 3), dtype=np.float32)
    trans = float(np.exp(-alpha_per_sheet))

    # Proportional light-consistent cast-shadow geometry (~4px dx, ~6px dy at ~1000px canvas) with tight
    # light-biased contact AO so lit top-left foreground edges (snouts, pine tips) stay razor-crisp without muddy halos.
    scale_px = max(float(ppm), min(H, W) / 203.2)
    dx_px = max(2, int(round(0.85 * scale_px)))
    dy_px = max(3, int(round(1.20 * scale_px)))
    M_shift = np.float32([[1, 0, dx_px], [0, 1, dy_px]])
    M_shift_ao = np.float32([[1, 0, 0.35 * dx_px], [0, 1, 0.35 * dy_px]])
    ao_sig = max(0.85, 0.32 * scale_px)
    ao_k = int(max(3, 2 * int(round(2.2 * ao_sig)) + 1))
    sh_sig = max(1.1, 0.72 * scale_px)
    sh_k = int(max(3, 2 * int(round(2.2 * sh_sig)) + 1))

    # Crisp 1-foam-layer cut-paper shadow kernels for the frontmost opaque arch frame & recessed moon aperture
    dx_fr = max(2, int(round(0.68 * scale_px)))
    dy_fr = max(2, int(round(0.96 * scale_px)))
    M_shift_fr = np.float32([[1, 0, dx_fr], [0, 1, dy_fr]])
    M_shift_fr_ao = np.float32([[1, 0, 0.35 * dx_fr], [0, 1, 0.35 * dy_fr]])
    ao_sig_fr = max(0.85, 0.36 * scale_px)
    ao_k_fr = int(max(3, 2 * int(round(2.0 * ao_sig_fr)) + 1))
    sh_sig_fr = max(1.0, 0.56 * scale_px)
    sh_k_fr = int(max(3, 2 * int(round(2.0 * sh_sig_fr)) + 1))

    # Subtle rear LED diffuser bloom behind the deepest layers only (keeps mid/foreground silhouettes razor-sharp)
    diff_sig = max(0.6, 0.30 * scale_px)
    diff_k = int(max(3, 2 * int(round(2.0 * diff_sig)) + 1))

    n_real = len(masks_b2f)
    n_layers = max(2, n_real)
    # Identify a shared outer arch/oval frame housing (front sheet covering outer border with an open interior window)
    # so stacked clamp_interior borders on L01..L(n-2) do not pile 4x 25px blur halos onto the cut-paper arch rim!
    front_frame_b = None
    if n_real >= 4:
        fm_cand = masks_b2f[-1] > 0
        if fm_cand[0, :].all() and fm_cand[-1, :].all() and fm_cand[:, 0].all() and fm_cand[:, -1].all() and (~fm_cand).any():
            front_frame_b = fm_cand

    fg_idx = (n_real - 2) if front_frame_b is not None else max(0, n_real - 1)
    # Detect single-layer de-ghosted foreground silhouettes (non-overlapping with fg_idx - 1 inside the viewing aperture):
    # unlike recessed sheets inside the glowing white cavity, a clean single-layer front silhouette faces out into the dark room
    # with zero front white-cavity scatter, yielding crisp deep silhouette separation from the mid-foreground sheet behind it.
    fg_atten_mult = 1.0
    if n_real >= 5 and fg_idx >= 2:
        if front_frame_b is not None:
            view_win = ~front_frame_b
        else:
            ins_px = max(4, int(round(5.0 * scale_px)))
            view_win = np.zeros((H, W), dtype=bool)
            if H > 2 * ins_px and W > 2 * ins_px:
                view_win[ins_px:H - ins_px, ins_px:W - ins_px] = True
            else:
                view_win[:, :] = True
        fg_in = (masks_b2f[fg_idx] > 0) & view_win
        fg_area = int(fg_in.sum())
        if fg_area >= 64:
            prev_in = (masks_b2f[fg_idx - 1] > 0) & view_win
            ov_ratio = float((fg_in & prev_in).sum()) / float(fg_area)
            non_ov = float(np.clip(1.0 - ov_ratio, 0.0, 1.0))
            fg_atten_mult = 1.0 + 0.95 * non_ov

    fr_alpha = None
    fr_shadow_field = None
    for k, m in enumerate(masks_b2f):
        m_b = m > 0
        alpha_edge = _smooth_mask_alpha(m_b.astype(np.uint8))
        if k > 0:
            if k <= 2:
                rear_glow = cv2.GaussianBlur(light, (diff_k, diff_k), sigmaX=diff_sig, sigmaY=diff_sig, borderType=cv2.BORDER_REPLICATE)
                light = 0.88 * light + 0.12 * rear_glow

            is_front_frame = (front_frame_b is not None and k == n_real - 1)
            if is_front_frame:
                # Frontmost opaque housing frame: precompute its crisp 1-foam-layer 3D cast shadow + cavity AO field
                # and apply it post-exposure so foreground silhouette L05 keeps full 3D shadow relief against L06!
                fr_alpha = alpha_edge
                ao_dir_fr = cv2.warpAffine(alpha_edge, M_shift_fr_ao, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                ao_blur = cv2.GaussianBlur(ao_dir_fr, (ao_k_fr, ao_k_fr), sigmaX=ao_sig_fr, sigmaY=ao_sig_fr, borderType=cv2.BORDER_REPLICATE)
                sh_dir = cv2.warpAffine(alpha_edge, M_shift_fr, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                sh_blur = cv2.GaussianBlur(sh_dir, (sh_k_fr, sh_k_fr), sigmaX=sh_sig_fr, sigmaY=sh_sig_fr, borderType=cv2.BORDER_REPLICATE)
                fr_shadow_field = np.clip(0.28 * ao_blur + 0.72 * sh_blur, 0.0, 1.0)
                open_factor = 1.0
                t_sheet = trans
            else:
                # Interior backlit sheets: cast volumetric 3D relief strictly from interior silhouettes (~front_frame_b)
                # so the shared clamped outer frame border never piles muddy wide-kernel halos along the arch rim!
                sh_src = _smooth_mask_alpha((m_b & (~front_frame_b)).astype(np.uint8)) if front_frame_b is not None else alpha_edge
                if k == 1:
                    # Crisp 1-foam-layer directional recessed aperture shadow around moon/backdrop opening
                    ao_dir_1 = cv2.warpAffine(sh_src, M_shift_fr_ao, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    ao_blur = cv2.GaussianBlur(ao_dir_1, (ao_k_fr, ao_k_fr), sigmaX=ao_sig_fr, sigmaY=ao_sig_fr, borderType=cv2.BORDER_REPLICATE)
                    sh_dir = cv2.warpAffine(sh_src, M_shift_fr, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    sh_blur = cv2.GaussianBlur(sh_dir, (sh_k_fr, sh_k_fr), sigmaX=sh_sig_fr, sigmaY=sh_sig_fr, borderType=cv2.BORDER_REPLICATE)
                    shadow_field = np.clip(0.24 * ao_blur + 0.76 * sh_blur, 0.0, 1.0)
                    shadow_depth = 0.42  # ~19-28% post-shoulder recessed cardstock shadow depth across moon rim
                else:
                    ao_dir = cv2.warpAffine(sh_src, M_shift_ao, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    ao_blur = cv2.GaussianBlur(ao_dir, (ao_k, ao_k), sigmaX=ao_sig, sigmaY=ao_sig, borderType=cv2.BORDER_REPLICATE)
                    sh_dir = cv2.warpAffine(sh_src, M_shift, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    sh_blur = cv2.GaussianBlur(sh_dir, (sh_k, sh_k), sigmaX=sh_sig, sigmaY=sh_sig, borderType=cv2.BORDER_REPLICATE)
                    depth_t = min(1.0, max(0.0, float(k - 1) / float(max(1, n_layers - 2))))
                    dir_w = 0.76 + 0.14 * (depth_t ** 1.2)
                    shadow_field = np.clip((1.0 - dir_w) * ao_blur + dir_w * sh_blur, 0.0, 1.0)
                    shadow_depth = 0.04 + 0.50 * (depth_t ** 2.0)  # deep progressive relief with crisp directional cast shadow
                open_factor = 1.0 - shadow_depth * shadow_field
                t_sheet = float(np.exp(-alpha_per_sheet * fg_atten_mult)) if (k == fg_idx and fg_atten_mult > 1.001) else trans
            atten = (alpha_edge * t_sheet + (1.0 - alpha_edge) * open_factor)[..., None]
        else:
            atten = ((1.0 - alpha_edge) + alpha_edge * trans)[..., None]
        light = light * atten

    luma = light[..., 0]
    if n_real <= 1:
        exposed = light * led_vec
    elif front_frame_b is not None:
        # Anchor interior shadowbox exposure strictly inside the viewing aperture (~front_frame_b) with warm backlit
        # paper-core floor (~0.198 -> rich warm dark-amber/bronze foreground L05) clearly separated from the truly
        # opaque outer arch housing frame L06 (~0.050), then apply L06's crisp 3D inner-frame shadow & cut-edge rim sheen.
        win = ~front_frame_b
        fg_vis = win & (masks_b2f[fg_idx] > 0)
        lo_w = float(np.percentile(luma[fg_vis], 15.0)) if int(fg_vis.sum()) >= 64 else float(np.percentile(luma[win], 1.5))
        hi_w = float(np.percentile(luma[win], 99.5))
        if hi_w - lo_w > 1e-4:
            norm = np.clip((luma - lo_w) / (hi_w - lo_w), 0.0, 1.0)
            # Smooth strictly-monotonic backlit highlight shoulder models glowing 1-2 sheet diffuser transmittance
            tm = np.clip((norm ** 0.98) + 0.50 * (norm ** 2) * (1.0 - norm), 0.0, 1.0)
            exp_win = 0.215 + 0.768 * tm
            if fr_shadow_field is not None:
                exp_win = exp_win * (1.0 - 0.38 * fr_shadow_field)
            if fr_alpha is None:
                fr_alpha = _smooth_mask_alpha(front_frame_b.astype(np.uint8))
            # Crisp warm backlit cut-paper edge catch-light along L06's inner aperture lip, modulated by the
            # local backlit aperture radiance right behind the bezel so bright sky/cloud edges catch warm light
            # while dark unlit foreground cliffs fade naturally to near-zero catch-light (zero synthetic tan pinstripe!).
            r_rim = max(2, int(round(0.45 * scale_px)))
            k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rim + 1, 2 * r_rim + 1))
            fr_inner_er = cv2.erode(fr_alpha, k_rim)
            rim_band = np.clip((fr_alpha - fr_inner_er) * 1.45, 0.0, 1.0)
            rim_sheen = cv2.GaussianBlur(rim_band, (5, 5), sigmaX=0.95) * fr_alpha
            win_f = win.astype(np.float32)
            rad_sig = max(2.0, 1.6 * scale_px)
            rad_k = int(max(5, 2 * int(round(2.2 * rad_sig)) + 1))
            rad_num = cv2.GaussianBlur(tm * win_f, (rad_k, rad_k), sigmaX=rad_sig, sigmaY=rad_sig, borderType=cv2.BORDER_REPLICATE)
            rad_den = cv2.GaussianBlur(win_f, (rad_k, rad_k), sigmaX=rad_sig, sigmaY=rad_sig, borderType=cv2.BORDER_REPLICATE)
            local_rad = np.clip(rad_num / np.maximum(rad_den, 1e-4), 0.0, 1.0)
            rim_rad_w = np.clip((local_rad - 0.05) / 0.55, 0.0, 1.0) ** 1.15
            # Subtle ambient-lit matte charcoal-slate bezel clearly separated from warm backlit dark-bronze L05 cliff/trees
            rng_fr = np.random.default_rng(7)
            fr_grain = rng_fr.normal(0.0, 1.1, (H, W, 1)).astype(np.float32)
            fr_base_rgb = np.array([18.0, 20.0, 24.0], dtype=np.float32)[None, None, :] + fr_grain
            fr_rgb = np.clip(fr_base_rgb + (rim_sheen * rim_rad_w * 0.28)[..., None] * led_vec[None, None, :], 0.0, 255.0)
            win_rgb = exp_win[..., None] * led_vec[None, None, :]
            exposed = (1.0 - fr_alpha[..., None]) * win_rgb + fr_alpha[..., None] * fr_rgb
        else:
            exposed = light * led_vec
    else:
        fg_vis = masks_b2f[fg_idx] > 0
        lo = float(np.percentile(luma[fg_vis], 15.0)) if int(fg_vis.sum()) >= 64 else float(np.percentile(luma, 1.5))
        hi = float(np.percentile(luma, 99.5))
        if hi - lo > 1e-4:
            norm = np.clip((luma - lo) / (hi - lo), 0.0, 1.0)
            exposed = (0.145 + 0.835 * (norm ** 0.90))[..., None] * led_vec
        else:
            exposed = light * led_vec
    return np.clip(exposed, 0, 255).astype(np.uint8)
