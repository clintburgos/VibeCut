"""Human-placeable foam-tape blueprint with C-speed geodesic stability, strict coplanar Z-support, and high-contrast print overlays."""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from contracts import (
    DEFAULT_ADHESIVE_SHEET_THICKNESS_MM,
    DEFAULT_FLUSH_SHEET_THICKNESS_MM,
    DEFAULT_ZONE_FOAM_MM,
    MAX_STACK_HEIGHT_MM,
    VALID_STYLE_PROFILES,
    fmt_strip_mm as _fmt_strip_mm,
    map_sub_stack_to_canonical_bonding,
)
from .geom_ops import _geodesic_bfs_dist_mm

COPLANAR_TOL_MM = 0.12  # Max +/-0.12mm (0.24mm total span < 1 sheet of 0.25mm cardstock)


def _fast_edt(mask_bool: np.ndarray) -> np.ndarray:
    """Exact L2 Euclidean distance transform via OpenCV C++ Felzenszwalb kernel (~10x faster than scipy)."""
    u8 = np.ascontiguousarray(mask_bool, dtype=np.uint8)
    if not u8.any():
        return np.zeros(u8.shape, dtype=np.float32)
    if u8.all():
        return np.full(u8.shape, float(max(u8.shape)), dtype=np.float32)
    return cv2.distanceTransform(u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)


def _bilinear_sample(arr: np.ndarray, x: float, y: float) -> float:
    """Evaluate arr at continuous pixel coordinate (x, y) via bilinear interpolation, returning -1.0 if out of bounds."""
    H, W = arr.shape
    if x < 0.0 or y < 0.0 or x > float(W - 1) or y > float(H - 1):
        return -1.0
    x0 = int(math.floor(x))
    y0 = int(math.floor(y))
    x1 = min(W - 1, x0 + 1)
    y1 = min(H - 1, y0 + 1)
    fx = x - float(x0)
    fy = y - float(y0)
    return (
        (1.0 - fx) * (1.0 - fy) * float(arr[y0, x0])
        + fx * (1.0 - fy) * float(arr[y0, x1])
        + (1.0 - fx) * fy * float(arr[y1, x0])
        + fx * fy * float(arr[y1, x1])
    )


def _strip_rect_mask_and_corners(
    H: int,
    W: int,
    p1: tuple[int, int],
    p2: tuple[int, int],
    width_mm: float,
    len_mm: float,
    ppm: float,
) -> tuple[np.ndarray, list[tuple[float, float]], bool]:
    """Rasterize a physical rectangular foam strip/pad covering all 4 sharp corners and return (mask_u8, corners_xy, oob)."""
    mask_u8 = np.zeros((H, W), dtype=np.uint8)
    x1, y1 = float(p1[0]), float(p1[1])
    x2, y2 = float(p2[0]), float(p2[1])
    dx, dy = x2 - x1, y2 - y1
    cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
    w_px = max(1.0, float(width_mm) * float(ppm))
    seg_px = math.hypot(dx, dy)
    len_px = max(float(len_mm) * float(ppm), seg_px + 1.0, 1.0)
    hl = 0.5 * len_px
    hw = 0.5 * w_px

    if abs(dy) <= 1e-6:
        corners = [
            (cx - hl, cy - hw),
            (cx + hl, cy - hw),
            (cx + hl, cy + hw),
            (cx - hl, cy + hw),
        ]
        rx0 = int(math.floor(cx - hl + 0.5))
        rx1 = int(math.ceil(cx + hl - 0.5))
        ry0 = int(math.floor(cy - hw + 0.5))
        ry1 = int(math.ceil(cy + hw - 0.5))
        oob = rx0 < 0 or ry0 < 0 or rx1 >= W or ry1 >= H or any(
            kx < 0.0 or ky < 0.0 or kx > float(W - 1) or ky > float(H - 1) for kx, ky in corners
        )
        cx0, cy0 = max(0, rx0), max(0, ry0)
        cx1, cy1 = min(W - 1, rx1), min(H - 1, ry1)
        if cx0 <= cx1 and cy0 <= cy1:
            cv2.rectangle(mask_u8, (cx0, cy0), (cx1, cy1), 1, -1)
    elif abs(dx) <= 1e-6:
        corners = [
            (cx - hw, cy - hl),
            (cx + hw, cy - hl),
            (cx + hw, cy + hl),
            (cx - hw, cy + hl),
        ]
        rx0 = int(math.floor(cx - hw + 0.5))
        rx1 = int(math.ceil(cx + hw - 0.5))
        ry0 = int(math.floor(cy - hl + 0.5))
        ry1 = int(math.ceil(cy + hl - 0.5))
        oob = rx0 < 0 or ry0 < 0 or rx1 >= W or ry1 >= H or any(
            kx < 0.0 or ky < 0.0 or kx > float(W - 1) or ky > float(H - 1) for kx, ky in corners
        )
        cx0, cy0 = max(0, rx0), max(0, ry0)
        cx1, cy1 = min(W - 1, rx1), min(H - 1, ry1)
        if cx0 <= cx1 and cy0 <= cy1:
            cv2.rectangle(mask_u8, (cx0, cy0), (cx1, cy1), 1, -1)
    else:
        ux, uy = dx / seg_px, dy / seg_px
        nx, ny = -uy, ux
        corners = [
            (cx - hl * ux - hw * nx, cy - hl * uy - hw * ny),
            (cx + hl * ux - hw * nx, cy + hl * uy - hw * ny),
            (cx + hl * ux + hw * nx, cy + hl * uy + hw * ny),
            (cx - hl * ux + hw * nx, cy - hl * uy + hw * ny),
        ]
        oob = any(kx < 0.0 or ky < 0.0 or kx > float(W - 1) or ky > float(H - 1) for kx, ky in corners)
        pts = np.round(np.array(corners, dtype=np.float64)).astype(np.int32)
        cv2.fillConvexPoly(mask_u8, pts, 1)
    return mask_u8, corners, oob


def _geodesic_dist_from_seeds_mm(
    comp_mask: np.ndarray,
    seed_mask: np.ndarray,
    ppm: float,
    max_mm: float = 3.2,
) -> np.ndarray:
    """Compute exact 8-connected geodesic distance (mm) inside comp_mask from seed_mask up to max_mm without crossing air."""
    out = np.full(comp_mask.shape, np.inf, dtype=np.float32)
    if not seed_mask.any():
        return out
    out[seed_mask] = 0.0
    overhang = comp_mask & (~seed_mask)
    if not overhang.any():
        return out
    ys, xs = np.where(overhang)
    H_c, W_c = comp_mask.shape
    y0 = max(0, int(ys.min()) - 1)
    y1 = min(H_c, int(ys.max()) + 2)
    x0 = max(0, int(xs.min()) - 1)
    x1 = min(W_c, int(xs.max()) + 2)

    oh = overhang[y0:y1, x0:x1]
    sd = seed_mask[y0:y1, x0:x1]
    in_comp = oh | sd
    dist = np.full(oh.shape, np.inf, dtype=np.float32)
    dist[sd] = 0.0
    max_steps = max(1, int(math.ceil(float(max_mm) * float(ppm))) + 1)
    diag = np.float32(1.4142135)
    orth = np.float32(1.0)
    h_r, w_r = dist.shape

    for _ in range(max_steps):
        prev = dist.copy()
        if h_r > 1:
            np.minimum(dist[1:, :], prev[:-1, :] + orth, out=dist[1:, :])
            np.minimum(dist[:-1, :], prev[1:, :] + orth, out=dist[:-1, :])
        if w_r > 1:
            np.minimum(dist[:, 1:], prev[:, :-1] + orth, out=dist[:, 1:])
            np.minimum(dist[:, :-1], prev[:, 1:] + orth, out=dist[:, :-1])
        if h_r > 1 and w_r > 1:
            np.minimum(dist[1:, 1:], prev[:-1, :-1] + diag, out=dist[1:, 1:])
            np.minimum(dist[1:, :-1], prev[:-1, 1:] + diag, out=dist[1:, :-1])
            np.minimum(dist[:-1, 1:], prev[1:, :-1] + diag, out=dist[:-1, 1:])
            np.minimum(dist[:-1, :-1], prev[1:, 1:] + diag, out=dist[:-1, :-1])
        dist[~in_comp] = np.inf
        dist[sd] = 0.0
        if np.array_equal(dist, prev):
            break

    out[y0:y1, x0:x1] = np.where(comp_mask[y0:y1, x0:x1], dist / np.float32(ppm), np.inf)
    return out


def _best_strip_segment(mask_band, min_len_px, horizontal=True, prefer_last=False, score_map=None):
    """Find longest contiguous safe segment in a band, breaking ties toward outermost rim or highest score_map."""
    if not mask_band.any():
        return None
    arr = mask_band if horizontal else mask_band.T
    s_arr = None if score_map is None else (score_map if horizontal else score_map.T)
    n_lines = arr.shape[0]
    best_len = 0
    best_score = -1.0
    best_line = -1
    best_s = 0
    best_e = 0
    indices = range(n_lines - 1, -1, -1) if prefer_last else range(n_lines)
    for idx in indices:
        row = arr[idx]
        min_need = max(min_len_px, best_len if s_arr is not None else best_len + 1)
        if int(row.sum()) < min_need:
            continue
        padded = np.empty(row.size + 2, dtype=np.int8)
        padded[0] = 0
        padded[1:-1] = row
        padded[-1] = 0
        d = np.diff(padded)
        starts = np.flatnonzero(d == 1)
        ends = np.flatnonzero(d == -1)
        if starts.size == 0:
            continue
        lens = ends - starts
        max_l = int(lens.max())
        if max_l < min_len_px or max_l < best_len:
            continue
        if s_arr is None:
            if max_l > best_len:
                j = int(np.argmax(lens))
                best_len = max_l
                best_line = idx
                best_s = int(starts[j])
                best_e = int(ends[j]) - 1
        else:
            cand_js = np.flatnonzero(lens == max_l)
            row_s = s_arr[idx]
            for j in cand_js:
                s0, e0 = int(starts[j]), int(ends[j])
                sc = float(row_s[s0:e0].mean())
                if max_l > best_len or (max_l == best_len and sc > best_score):
                    best_len = max_l
                    best_score = sc
                    best_line = idx
                    best_s = s0
                    best_e = e0 - 1
    if best_line < 0:
        return None
    if horizontal:
        return ((best_s, best_line), (best_e, best_line), float(best_len))
    return ((best_line, best_s), (best_line, best_e), float(best_len))


def _ds_to_full(sx: int, sy: int, w_ds: int, h_ds: int, W: int, H: int) -> tuple[int, int]:
    """Project downsampled pixel center (sx, sy) to exact full-resolution (cx, cy) strictly inside canvas."""
    cx = int(round((sx + 0.5) * float(W) / float(w_ds) - 0.5))
    cy = int(round((sy + 0.5) * float(H) / float(h_ds) - 0.5))
    return max(0, min(W - 1, cx)), max(0, min(H - 1, cy))


def _dominant_host_layer(top_layer_id: np.ndarray, region_mask: np.ndarray, fallback: int = 0) -> int:
    """Return the dominant underlying cardstock layer index beneath region_mask."""
    vals = top_layer_id[region_mask]
    vals = vals[vals >= 0]
    if vals.size == 0:
        return fallback
    return int(np.bincount(vals).argmax())


def _largest_coplanar_plateau(cand_mask: np.ndarray, z_surface: np.ndarray, tol_mm: float = COPLANAR_TOL_MM):
    """Select the single largest coplanar Z plateau (<= tol_mm around plateau Z) inside cand_mask."""
    if not cand_mask.any():
        return cand_mask, 0.0
    z_cands = np.unique(np.round(z_surface[cand_mask] * 20.0).astype(np.int32)) / 20.0
    best_plat = None
    best_area = -1
    best_z = float(np.median(z_surface[cand_mask]))
    for zp in z_cands:
        pmask = cand_mask & (np.abs(z_surface - float(zp)) <= tol_mm)
        parea = int(pmask.sum())
        if parea > best_area:
            best_area = parea
            best_plat = pmask
            best_z = float(np.median(z_surface[pmask]))
    if best_plat is None:
        return cand_mask, best_z
    return best_plat, best_z


def _filter_min_region_mask(mask: np.ndarray, min_px: int) -> np.ndarray:
    """Keep only 8-connected components of mask with pixel area >= min_px."""
    if not mask.any() or int(mask.sum()) < min_px:
        return np.zeros_like(mask, dtype=bool)
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return np.zeros_like(mask, dtype=bool)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_px
    keep[0] = False
    if not keep.any():
        return np.zeros_like(mask, dtype=bool)
    return keep[cc]


def _is_full_sheet_frame(mask: np.ndarray) -> bool:
    """Return True if mask spans all 4 outer canvas borders (framed shadowbox / lightbox sheet)."""
    if mask.ndim != 2 or mask.shape[0] < 4 or mask.shape[1] < 4:
        return False
    top_cov = float(mask[:2, :].any(axis=0).mean())
    bot_cov = float(mask[-2:, :].any(axis=0).mean())
    lft_cov = float(mask[:, :2].any(axis=1).mean())
    rgt_cov = float(mask[:, -2:].any(axis=1).mean())
    return min(top_cov, bot_cov, lft_cov, rgt_cov) >= 0.85


def _compute_exposed_edt_mm(
    masks_b2f,
    idx: int,
    ppm: float,
    is_framed_i: bool,
) -> np.ndarray:
    """Compute Euclidean distance (mm) from each pixel to the nearest EXPOSED cut edge visible at oblique angles.

    Exposed edges exclude: (a) voids buried >= 1.0 mm beneath upper layers > idx, and (b) on full-sheet
    framed shadowbox/lightbox layers, the outer frame rabbet perimeter and corner registration pinholes.
    """
    m_i = masks_b2f[idx].astype(bool)
    H, W = m_i.shape
    upper_union = np.zeros((H, W), dtype=bool)
    for j in range(idx + 1, len(masks_b2f)):
        upper_union |= masks_b2f[j].astype(bool)
    if upper_union.any():
        pad_u = _is_full_sheet_frame(upper_union)
        edt_u_mm = _fast_edt(
            np.pad(upper_union, 1, constant_values=pad_u)
        )[1:-1, 1:-1] / float(ppm)
        hidden_cover = edt_u_mm >= 1.0
    else:
        pad_u = False
        hidden_cover = np.zeros((H, W), dtype=bool)

    exp_void = (~m_i) & (~hidden_cover)
    if is_framed_i:
        if exp_void.any():
            n_cc, cc, stats, centroids = cv2.connectedComponentsWithStats(exp_void.astype(np.uint8), connectivity=4)
            pin_max_px = 7.0 * float(ppm) * float(ppm)
            corner_lim = 10.0 * float(ppm)
            for cid in range(1, n_cc):
                if int(stats[cid, cv2.CC_STAT_AREA]) <= pin_max_px:
                    cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
                    if (cx < corner_lim or cx > float(W) - corner_lim) and (cy < corner_lim or cy > float(H) - corner_lim):
                        exp_void[cc == cid] = False
        if not exp_void.any():
            return np.full((H, W), 999.0, dtype=np.float32)
        return (np.maximum(0.0, _fast_edt(~exp_void) - 0.5) / float(ppm)).astype(np.float32)

    if pad_u:
        inv_exp = np.ones((H + 2, W + 2), dtype=bool)
        inv_exp[1:-1, 1:-1] = ~exp_void
        inv_exp[0, 1:-1] = hidden_cover[0, :]
        inv_exp[-1, 1:-1] = hidden_cover[-1, :]
        inv_exp[1:-1, 0] = hidden_cover[:, 0]
        inv_exp[1:-1, -1] = hidden_cover[:, -1]
        if not (~inv_exp).any():
            return np.full((H, W), 999.0, dtype=np.float32)
        return (np.maximum(0.0, _fast_edt(inv_exp)[1:-1, 1:-1] - 0.5) / float(ppm)).astype(np.float32)

    return (
        np.maximum(
            0.0,
            _fast_edt(np.pad(~exp_void, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
        ) / float(ppm)
    ).astype(np.float32)


def compute_human_foam_placements(
    masks_b2f,
    bondings,
    ppm,
    dot_d_mm=4.0,
    strip_w_mm=3.0,
    margin_mm=1.0,
    max_cantilever_mm=52.0,
    max_dots=20,
    perimeter_only=False,
    opaque_border_mask=None,
    _allow_cliff_demote: bool = True,
    multipiece_layer_indices=None,
    sub_stack_bondings=None,
    depth_zone_ids=None,
    zone_foam_mm=None,
    layer_thicknesses_mm=None,
    style_profile="classic",
):
    """Place human-handleable foam strips (>=3mm/2.5mm) & pads (>=4mm/3.2mm) with oblique exposed-edge setback and strict coplanar Z-support."""
    H, W = masks_b2f[0].shape
    n_layers = len(masks_b2f)
    canon_style = str(style_profile or "classic").strip().lower()
    if canon_style not in VALID_STYLE_PROFILES:
        canon_style = "classic"
    has_hybrid_meta = bool(
        sub_stack_bondings is not None
        or depth_zone_ids is not None
        or (zone_foam_mm is not None and abs(float(zone_foam_mm) - 0.80) > 0.05)
        or layer_thicknesses_mm is not None
        or canon_style == "contour_relief"
    )
    foam_step_mm = float(zone_foam_mm) if zone_foam_mm is not None else (float(DEFAULT_ZONE_FOAM_MM) if has_hybrid_meta else 0.80)
    foam_step_mm = max(0.40, foam_step_mm)

    norm_sub_stack: list[str] = []
    sheet_thick_mm: list[float] = []
    step_thick_mm: list[float] = []
    eff_bondings = list(bondings)
    for li in range(n_layers):
        raw_sub = (
            str(sub_stack_bondings[li]).strip().upper()
            if (sub_stack_bondings is not None and li < len(sub_stack_bondings) and sub_stack_bondings[li] is not None)
            else ""
        )
        if li == 0:
            sub_i = "BASE"
        elif raw_sub:
            sub_i = raw_sub
            eff_bondings[li] = map_sub_stack_to_canonical_bonding(sub_i, str(eff_bondings[li]))
        else:
            b_u = str(eff_bondings[li]).strip().upper()
            sub_i = "FOAM_SPACER" if b_u == "FOAM_TAPE" else b_u
        norm_sub_stack.append(sub_i)

        if layer_thicknesses_mm is not None and li < len(layer_thicknesses_mm) and layer_thicknesses_mm[li] is not None:
            t_base = float(layer_thicknesses_mm[li])
        elif has_hybrid_meta:
            t_base = float(DEFAULT_FLUSH_SHEET_THICKNESS_MM)
        else:
            t_base = 0.25
        adh_t = float(DEFAULT_ADHESIVE_SHEET_THICKNESS_MM) if sub_i == "ADHESIVE_SHEET" else 0.0
        sheet_thick_mm.append(t_base)
        step_thick_mm.append(t_base + adh_t)

    def _dz_at(idx_i: int):
        if depth_zone_ids is not None and idx_i < len(depth_zone_ids):
            return depth_zone_ids[idx_i]
        return None

    def _hybrid_fields(idx_i: int, canon_bond: str, sp_layers: int) -> dict:
        if not has_hybrid_meta:
            return {}
        sub_lbl = norm_sub_stack[idx_i]
        if idx_i > 0 and canon_bond != "FOAM_TAPE" and sub_lbl == "FOAM_SPACER":
            sub_lbl = "ADHESIVE_SHEET" if canon_style == "contour_relief" else "FLAT_GLUE"
        return {
            "sub_stack_bonding": sub_lbl,
            "depth_zone_id": _dz_at(idx_i),
            "zone_foam_mm": round(foam_step_mm, 3),
            "foam_gap_mm": round(foam_step_mm * max(1, int(sp_layers)), 3) if canon_bond == "FOAM_TAPE" else 0.0,
            "layer_thickness_mm": round(sheet_thick_mm[idx_i], 3),
        }

    mp_set = {int(idx) for idx in (multipiece_layer_indices or ()) if 0 < int(idx) < len(masks_b2f)}
    opaque_border_b = opaque_border_mask.astype(bool) if opaque_border_mask is not None else None
    edt_border_mm = (
        np.maximum(
            0.0,
            _fast_edt(np.pad(opaque_border_b, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
        ) / float(ppm)
        if opaque_border_b is not None
        else None
    )
    max_dim_mm = max(float(H), float(W)) / float(ppm)
    base_hidden_margin = max(0.95, float(margin_mm))
    base_exposed_margin = max(base_hidden_margin, 2.5 if max_dim_mm > 115.0 else 2.0)
    eff_strip_pref = max(2.5, float(strip_w_mm))
    eff_pad_pref = max(3.2, float(dot_d_mm))

    ds = 4
    h_ds, w_ds = max(32, H // ds), max(32, W // ds)
    ppm_ds_x = float(ppm) * (float(w_ds) / float(max(1, W)))
    ppm_ds_y = float(ppm) * (float(h_ds) / float(max(1, H)))
    ppm_ds = 0.5 * (ppm_ds_x + ppm_ds_y)
    min_len_px = int(round(20.0 * ppm))
    min_len_sub_px = int(round(12.0 * ppm))
    min_len_rail_px = int(round(8.0 * ppm))
    bm = max(2, min(int(round(12.0 * ppm)), int(round(min(H, W) * 0.38))))
    min_pad_sep_ds = max(2, int(round(max(12.0, 2.5 * eff_pad_pref) * ppm_ds)))

    stack_has_frame = any(_is_full_sheet_frame(m.astype(bool)) for m in masks_b2f[1:])
    for mp_i in mp_set:
        eff_bondings[mp_i] = "FLAT_GLUE"
    below_union = masks_b2f[0].astype(bool).copy()
    solid_support = below_union.copy()
    base_z0 = round(float(step_thick_mm[0]), 3)
    z_surface = np.where(below_union, base_z0, 0.0).astype(np.float32)
    # Physical occupancy ceiling (includes cantilevered FLAT_GLUE hover flanges so later FOAM layers never interpenetrate!)
    z_ceiling = z_surface.copy()
    z_foam_floor = np.zeros((H, W), dtype=np.float32)
    top_layer_id = np.where(below_union, 0, -1).astype(np.int32)
    ceiling_layer_id = np.where(below_union, 0, -1).astype(np.int32)

    placements = [{
        "layer_idx": 0, "bonding": eff_bondings[0], "strips": [], "pads": [], "dots": [],
        "strip_mask": np.zeros((H, W), dtype=bool), "dot_mask": np.zeros((H, W), dtype=bool),
        "foam_over_air_px": 0, "edge_bleed_px": 0, "max_geo_mm": 0.0,
        "footprint_pieces": 0, "total_pieces": 0, "spacer_layers": 0,
        "stack_height_mm": round(base_z0, 2), "mount_host_layer": None, "strip_w_mm": 0.0,
        "pad_d_mm": 0.0, "dot_d_mm": 0.0, "min_pad_mm": 0.0, "min_exposed_setback_mm": None,
        "exposed_edge_violations": 0, "req_exposed_margin_mm": round(base_exposed_margin, 2),
        **_hybrid_fields(0, eff_bondings[0], 0),
    }]
    # Exact per-layer top-surface Z (mm) matching _extract_layer_z_mm & 2.5D/3D render ordering.
    z_cum: list[float] = [base_z0]

    def _layer_z_from_host(host: int | None, bond: str, sp_layers: int = 0, idx_i: int = 0) -> float:
        hz = z_cum[int(host)] if (host is not None and 0 <= int(host) < len(z_cum)) else (z_cum[-1] if z_cum else base_z0)
        sh_t = sheet_thick_mm[idx_i] if 0 <= idx_i < len(sheet_thick_mm) else 0.25
        st_t = step_thick_mm[idx_i] if 0 <= idx_i < len(step_thick_mm) else 0.25
        if bond == "FOAM_TAPE":
            return round(hz + foam_step_mm * max(1, int(sp_layers)) + sh_t, 3)
        if bond == "SHAKER_WALL_2X":
            return round(hz + 1.60 + sh_t, 3)
        if bond == "ACETATE_GLUE":
            return round(hz + 0.15, 3)
        return round(hz + st_t, 3)

    def _record_flat_glue(
        idx_i: int,
        m_mask: np.ndarray,
        bond_lbl: str,
    ):
        # Multi-piece FLAT_GLUE appliqué sheet: each discrete piece rests independently on its highest solid plateau.
        if idx_i in mp_set:
            n_cc_mp, cc_mp, st_mp, _ = cv2.connectedComponentsWithStats(m_mask.astype(np.uint8), connectivity=8)
            piece_count = max(0, int(n_cc_mp) - 1)
            air_defect = 0
            host_votes: dict[int, int] = {}
            host_z: dict[int, float] = {}
            m_area_mp = max(1, int(m_mask.sum()))
            # Capture pre-update overlap with every lower layer; use each layer's OWN z_cum[j] (never z_ceiling
            # polluted by taller upper layers) so sheet-level mount_host_layer never Z-inverts behind FOAM_TAPE.
            layer_ov_frac: dict[int, float] = {}
            for prev_j in range(idx_i):
                ov_j_px = int((m_mask & masks_b2f[prev_j].astype(bool)).sum())
                if ov_j_px > 0:
                    layer_ov_frac[prev_j] = float(ov_j_px) / float(m_area_mp)
            min_c_px = max(4, int(round(1.0 * float(ppm) * float(ppm))))
            for cid in range(1, n_cc_mp):
                cx_cc = int(st_mp[cid, cv2.CC_STAT_LEFT])
                cy_cc = int(st_mp[cid, cv2.CC_STAT_TOP])
                cw_cc = int(st_mp[cid, cv2.CC_STAT_WIDTH])
                ch_cc = int(st_mp[cid, cv2.CC_STAT_HEIGHT])
                ys_s = slice(cy_cc, cy_cc + ch_cc)
                xs_s = slice(cx_cc, cx_cc + cw_cc)
                comp_s = cc_mp[ys_s, xs_s] == cid
                # Evaluate discrete FLAT_GLUE appliqué against below_union (actual solid cardstock directly underneath,
                # using z_ceiling) rather than solid_support (which is False on framed interior overhangs spanning lower cutouts).
                c_contact = comp_s & below_union[ys_s, xs_s]
                if not c_contact.any():
                    air_defect += int(comp_s.sum())
                    solid_support[ys_s, xs_s][comp_s] = False
                    continue
                # A rigid cardstock appliqué rests on its HIGHEST meaningful underlying plateau (>=15% of piece & >=1mm^2)
                # so it never sinks downward through a closer FOAM_TAPE host layer (e.g. lotuses on L02 lily pads).
                zc_box = z_ceiling[ys_s, xs_s]
                comp_px_c = max(1, int(comp_s.sum()))
                c_plat = None
                c_base_z = float(np.median(zc_box[c_contact]))
                z_bins_mp = np.unique(np.round(zc_box[c_contact] * 20.0).astype(np.int32))
                for zb_mp in z_bins_mp[::-1]:
                    zv_mp = float(zb_mp) / 20.0
                    pm_mp = c_contact & (np.abs(zc_box - zv_mp) <= COPLANAR_TOL_MM)
                    pm_px = int(pm_mp.sum())
                    if pm_px >= min_c_px and (float(pm_px) / float(comp_px_c)) >= 0.15:
                        c_plat = pm_mp
                        c_base_z = float(np.median(zc_box[pm_mp]))
                        break
                if c_plat is None:
                    c_plat, c_base_z = _largest_coplanar_plateau(c_contact, zc_box, tol_mm=COPLANAR_TOL_MM)
                c_host = _dominant_host_layer(ceiling_layer_id[ys_s, xs_s], c_plat, fallback=max(0, idx_i - 1))
                # General per-piece anti-Z-inversion guard: never seat a piece on lower c_host if ANY elevated
                # solid layer j (z_cum[j] > z_cum[c_host]) overlaps >= 15% (and >= 1mm^2) of this piece.
                c_host_z = float(z_cum[c_host]) if 0 <= c_host < len(z_cum) else float(c_base_z)
                elev_piece_js: list[tuple[float, int, np.ndarray]] = []
                for prev_j in range(1, idx_i):
                    if float(z_cum[prev_j]) <= c_host_z + COPLANAR_TOL_MM:
                        continue
                    ov_p = comp_s & masks_b2f[prev_j][ys_s, xs_s].astype(bool)
                    ov_p_px = int(ov_p.sum())
                    if ov_p_px >= min_c_px and (float(ov_p_px) / float(comp_px_c)) >= 0.15:
                        elev_piece_js.append((round(float(z_cum[prev_j]), 3), prev_j, ov_p))
                if elev_piece_js:
                    elev_piece_js.sort(key=lambda t: (t[0], t[1]))
                    best_jz, best_j, best_ov_p = elev_piece_js[-1]
                    c_host = best_j
                    c_plat = best_ov_p
                    c_base_z = max(float(c_base_z), best_jz)
                host_votes[c_host] = host_votes.get(c_host, 0) + comp_px_c
                host_z[c_host] = max(host_z.get(c_host, 0.0), float(z_cum[c_host]) if 0 <= c_host < len(z_cum) else float(c_base_z))
                c_unb = comp_s & (~below_union[ys_s, xs_s])
                if int(c_unb.sum()) >= min_c_px:
                    geo_mm = _geodesic_dist_from_seeds_mm(comp_s, c_plat, float(ppm), max_mm=3.2)
                    if float(geo_mm[c_unb].max()) > 3.0:
                        air_defect += int(c_unb.sum())
                z_sub = z_surface[ys_s, xs_s]
                zc_sub = z_ceiling[ys_s, xs_s]
                tl_sub = top_layer_id[ys_s, xs_s]
                cl_sub = ceiling_layer_id[ys_s, xs_s]
                ss_sub = solid_support[ys_s, xs_s]
                c_plat_solid = c_plat & ss_sub
                if c_plat_solid.any():
                    z_sub[c_plat_solid] = np.maximum(z_sub[c_plat_solid], c_base_z + 0.25)
                    tl_sub[c_plat_solid] = idx_i
                zc_sub[comp_s] = np.maximum(zc_sub[comp_s], c_base_z + 0.25)
                cl_sub[comp_s] = idx_i
                hover_c = comp_s & (~c_plat_solid)
                if hover_c.any():
                    ss_sub[hover_c] = False
            # Choose sheet-level mount_host_layer using true per-layer z_cum[h]:
            # 1) Prefer highest-Z non-base layer covering >= 80% of this sheet.
            # 2) Else prefer highest-Z elevated host overlapping >= 15% of this sheet.
            # 3) Else fall back to largest piece-area host in host_votes.
            # 4) Universal anti-Z-inversion guard: NEVER mount on ANY lower host_id when an elevated
            #    layer j < idx_i (z_cum[j] > z_cum[host_id]) overlaps >= 15% of the sheet footprint!
            host_id = None
            full_cov_hosts = [
                h for h in range(1, idx_i)
                if layer_ov_frac.get(h, 0.0) >= 0.80
            ]
            if full_cov_hosts:
                host_id = max(
                    full_cov_hosts,
                    key=lambda h: (round(float(z_cum[h]), 3), h),
                )
            else:
                elevated_hosts = [
                    h for h in range(1, idx_i)
                    if float(z_cum[h]) > 0.25 + COPLANAR_TOL_MM
                    and (
                        layer_ov_frac.get(h, 0.0) >= 0.15
                        or (float(host_votes.get(h, 0)) / float(m_area_mp)) >= 0.15
                    )
                ]
                if elevated_hosts:
                    host_id = max(
                        elevated_hosts,
                        key=lambda h: (round(float(z_cum[h]), 3), h),
                    )
                elif host_votes:
                    host_id = max(
                        host_votes.items(),
                        key=lambda kv: (kv[1], round(float(z_cum[kv[0]]) if 0 <= kv[0] < len(z_cum) else host_z.get(kv[0], 0.0), 3), kv[0]),
                    )[0]
                else:
                    host_id = max(0, idx_i - 1)
            if host_id is not None and 0 <= int(host_id) < len(z_cum):
                cur_hz = float(z_cum[int(host_id)])
                blocking_js = [
                    j for j in range(1, idx_i)
                    if float(z_cum[j]) > cur_hz + COPLANAR_TOL_MM
                    and (
                        layer_ov_frac.get(j, 0.0) >= 0.15
                        or (float(host_votes.get(j, 0)) / float(m_area_mp)) >= 0.15
                    )
                ]
                if blocking_js:
                    host_id = max(blocking_js, key=lambda j: (round(float(z_cum[j]), 3), j))
            below_union[:] = below_union | m_mask
            placements.append({
                "layer_idx": idx_i, "bonding": "FLAT_GLUE", "strips": [], "pads": [], "dots": [],
                "strip_mask": np.zeros((H, W), dtype=bool), "dot_mask": np.zeros((H, W), dtype=bool),
                "foam_over_air_px": air_defect, "edge_bleed_px": 0, "max_geo_mm": 0.0,
                "footprint_pieces": 0, "total_pieces": 0, "spacer_layers": 0,
                "stack_height_mm": round(float(z_ceiling.max()), 2),
                "mount_host_layer": host_id, "strip_w_mm": 0.0,
                "pad_d_mm": 0.0, "dot_d_mm": 0.0, "min_pad_mm": 0.0, "min_exposed_setback_mm": None,
                "exposed_edge_violations": 0, "req_exposed_margin_mm": round(base_exposed_margin, 2),
                "is_multipiece_applique": bool(piece_count > 1),
                "applique_piece_count": int(piece_count),
                **_hybrid_fields(idx_i, "FLAT_GLUE", 0),
            })
            z_cum.append(_layer_z_from_host(host_id, "FLAT_GLUE", 0, idx_i))
            return

        # A rigid cardstock sheet rests on the HIGHEST meaningful solid contact plateau (never sinks through a taller pillar!).
        # Layers with zero solid contact (over air or exclusively over an unsupported hover flange) MUST fail foam_over_air_px > 0!
        contact = m_mask & solid_support
        any_below = m_mask & below_union
        if not contact.any():
            host_id = None
            air_defect = int(m_mask.sum())
            hover_base_z = float(z_ceiling[any_below].max()) if any_below.any() else 0.0
            z_ceiling[m_mask] = np.maximum(z_ceiling[m_mask], hover_base_z + step_thick_mm[idx_i])
            ceiling_layer_id[m_mask] = idx_i
            solid_support[m_mask] = False
        else:
            min_c_px = max(4, int(round(1.0 * float(ppm) * float(ppm))))
            z_bins_c = np.unique(np.round(z_surface[contact] * 20.0).astype(np.int32))
            plat_fg = None
            base_z = float(np.median(z_surface[contact]))
            for zb in z_bins_c[::-1]:
                zv = float(zb) / 20.0
                pm = contact & (np.abs(z_surface - zv) <= COPLANAR_TOL_MM)
                if int(pm.sum()) >= min_c_px:
                    plat_fg = pm
                    base_z = float(np.median(z_surface[pm]))
                    break
            if plat_fg is None:
                plat_fg, base_z = _largest_coplanar_plateau(contact, z_surface, tol_mm=COPLANAR_TOL_MM)
            # Determine host from the actual highest resting plateau plat_fg (never lower background layers)
            host_id = _dominant_host_layer(top_layer_id, plat_fg, fallback=max(0, idx_i - 1))
            if host_id is not None and 0 <= int(host_id) < len(z_cum):
                m_area_fg = max(1, int(m_mask.sum()))
                cur_hz_fg = float(z_cum[int(host_id)])
                min_higher_ov_px = (
                    max(min_c_px, int(round(2.0 * float(ppm) * float(ppm))))
                    if canon_style == "contour_relief"
                    else max(min_c_px, int(math.ceil(0.15 * float(m_area_fg))))
                )
                higher_solid_js = [
                    j for j in range(1, idx_i)
                    if float(z_cum[j]) > cur_hz_fg + COPLANAR_TOL_MM
                    and int((contact & masks_b2f[j].astype(bool)).sum()) >= min_higher_ov_px
                ]
                if higher_solid_js:
                    host_id = max(higher_solid_js, key=lambda j: (round(float(z_cum[j]), 3), j))
            host_foam_floor = float(np.median(z_foam_floor[plat_fg])) if plat_fg.any() else 0.0
            # Flag physical 3D hover-flange interpenetration for meaningful (>= 1.0 mm^2) connected regions above base_z
            raw_interpen = m_mask & below_union & (z_ceiling > base_z + COPLANAR_TOL_MM)
            interpen_mask = _filter_min_region_mask(raw_interpen, min_c_px)
            air_defect = int(interpen_mask.sum())
            if canon_style == "contour_relief":
                lower_cliff = contact & (z_surface < base_z - 0.80) & (np.abs(z_foam_floor - host_foam_floor) > 0.20)
            else:
                lower_cliff = contact & (z_surface < base_z - 0.80)
            unbacked = m_mask & (~solid_support)
            # Validate EVERY connected component independently so 100%-detached air/Z-cliff islands can NEVER be waived
            # via Euclidean distance across empty air, and attached overhangs use strict geodesic distance inside comp!
            if lower_cliff.any() or unbacked.any():
                n_cc_fg, cc_fg, st_fg, _ = cv2.connectedComponentsWithStats(m_mask.astype(np.uint8), connectivity=8)
                for cid in range(1, n_cc_fg):
                    cx_cc = int(st_fg[cid, cv2.CC_STAT_LEFT])
                    cy_cc = int(st_fg[cid, cv2.CC_STAT_TOP])
                    cw_cc = int(st_fg[cid, cv2.CC_STAT_WIDTH])
                    ch_cc = int(st_fg[cid, cv2.CC_STAT_HEIGHT])
                    ys_s = slice(cy_cc, cy_cc + ch_cc)
                    xs_s = slice(cx_cc, cx_cc + cw_cc)
                    comp_s = cc_fg[ys_s, xs_s] == cid
                    c_lower = comp_s & lower_cliff[ys_s, xs_s]
                    c_unb = comp_s & unbacked[ys_s, xs_s]
                    if not c_lower.any() and not c_unb.any():
                        continue
                    c_plat = comp_s & plat_fg[ys_s, xs_s]
                    if canon_style == "contour_relief":
                        c_same_zone = (
                            comp_s
                            & solid_support[ys_s, xs_s]
                            & (np.abs(z_foam_floor[ys_s, xs_s] - host_foam_floor) <= 0.20)
                            & (~interpen_mask[ys_s, xs_s])
                        )
                        c_seed = c_same_zone if c_same_zone.any() else c_plat
                    else:
                        c_seed = c_plat
                    c_unb_only = c_unb & (~interpen_mask[ys_s, xs_s])
                    if not c_seed.any():
                        # 100%-detached component (over empty air or dropped onto a >0.80mm lower Z-cliff): NEVER waive!
                        air_defect += int(c_lower.sum()) + int(c_unb_only.sum())
                        continue
                    c_unb_px = int(c_unb.sum())
                    c_unb_frac = float(c_unb_px) / float(max(1, int(comp_s.sum())))
                    in_same_fz = (
                        (np.abs(z_foam_floor[ys_s, xs_s] - host_foam_floor) <= 0.20)
                        & ((z_ceiling[ys_s, xs_s] - base_z) <= COPLANAR_TOL_MM)
                        & ((base_z - z_ceiling[ys_s, xs_s]) <= 0.80)
                    )
                    same_foam_zone_lam = bool(
                        canon_style == "contour_relief"
                        and norm_sub_stack[idx_i] == "ADHESIVE_SHEET"
                        and c_unb_px >= 4
                        and (not (c_unb & (~below_union[ys_s, xs_s])).any())
                        and float(in_same_fz[c_unb].mean()) >= 0.985
                    )
                    coplanar_lam = bool(
                        same_foam_zone_lam
                        or (
                            c_unb_px >= 4
                            and (c_unb_frac < 0.05 or canon_style == "contour_relief")
                            and (not (c_unb & (~below_union[ys_s, xs_s])).any())
                            and float(np.abs(z_ceiling[ys_s, xs_s][c_unb] - base_z).max()) <= COPLANAR_TOL_MM
                        )
                    )
                    geo_mm = _geodesic_dist_from_seeds_mm(
                        comp_s, c_seed, float(ppm), max_mm=10.5
                    )
                    c_lower_px = int(c_lower.sum())
                    if c_lower_px >= min_c_px:
                        c_contact_px = int((comp_s & contact[ys_s, xs_s]).sum())
                        c_lower_far = c_lower & (geo_mm > 1.5)
                        far_lower_frac = float(int(c_lower_far.sum())) / float(max(1, c_contact_px))
                        far_over3_frac = float(int((c_lower & (geo_mm > 3.0)).sum())) / float(max(1, int(comp_s.sum())))
                        max_cliff_geo_mm = float(geo_mm[c_lower].max())
                        if (
                            max_cliff_geo_mm > 10.0
                            or (
                                (not (canon_style == "contour_relief" and max_cliff_geo_mm <= 9.0))
                                and (far_lower_frac >= 0.05 or far_over3_frac >= 0.03)
                            )
                        ):
                            air_defect += c_lower_px
                    if c_unb_px >= 4:
                        max_unb_geo_mm = float(geo_mm[c_unb].max())
                        unb_limit = 8.0 if coplanar_lam else 3.0
                        is_frame_bevel_lip = False
                        if (
                            canon_style == "contour_relief"
                            and norm_sub_stack[idx_i] == "ADHESIVE_SHEET"
                            and coplanar_lam
                            and host_id is not None
                            and 0 <= int(host_id) < idx_i
                        ):
                            # Flush-laminated contour_relief ADHESIVE_SHEET (100% backed by coplanar cardstock beneath with 0 air overhang).
                            is_frame_bevel_lip = True
                        elif (
                            host_id is not None
                            and 0 <= int(host_id) < idx_i
                            and _is_full_sheet_frame(m_mask)
                            and _is_full_sheet_frame(plat_fg)
                        ):
                            host_m = masks_b2f[int(host_id)].astype(bool)
                            ov_host_s = comp_s & host_m[ys_s, xs_s]
                            if ov_host_s.any() and max_unb_geo_mm <= 6.0:
                                geo_host_mm = _geodesic_dist_from_seeds_mm(comp_s, ov_host_s, float(ppm), max_mm=4.0)
                                is_frame_bevel_lip = float(geo_host_mm[c_unb].max()) <= 3.2 + 1e-6
                        if (not is_frame_bevel_lip) and (
                            max_unb_geo_mm > unb_limit or ((not coplanar_lam) and c_unb_frac >= 0.10 and max_unb_geo_mm > 1.5)
                        ):
                            air_defect += int(c_unb_only.sum())
            if air_defect == 0:
                flush_backed = plat_fg | (
                    m_mask & solid_support & (z_surface >= base_z - 0.75) & (~interpen_mask)
                )
                if canon_style == "contour_relief":
                    flush_backed = (
                        flush_backed
                        | (m_mask & solid_support & (np.abs(z_foam_floor - host_foam_floor) <= 0.20) & (~interpen_mask))
                        | (m_mask & below_union & (np.abs(z_ceiling - base_z) <= COPLANAR_TOL_MM) & (~interpen_mask))
                        | (
                            m_mask
                            & below_union
                            & (np.abs(z_foam_floor - host_foam_floor) <= 0.20)
                            & ((z_ceiling - base_z) <= COPLANAR_TOL_MM)
                            & ((base_z - z_ceiling) <= 0.80)
                            & (~interpen_mask)
                        )
                    )
            else:
                flush_backed = plat_fg
            z_surface[flush_backed] = np.maximum(z_surface[flush_backed], base_z + step_thick_mm[idx_i])
            z_ceiling[m_mask] = np.maximum(z_ceiling[m_mask], base_z + step_thick_mm[idx_i])
            top_layer_id[flush_backed] = idx_i
            ceiling_layer_id[m_mask] = idx_i
            hover = m_mask & (~flush_backed)
            if hover.any():
                solid_support[hover] = False
        below_union[:] = below_union | m_mask
        placements.append({
            "layer_idx": idx_i, "bonding": bond_lbl, "strips": [], "pads": [], "dots": [],
            "strip_mask": np.zeros((H, W), dtype=bool), "dot_mask": np.zeros((H, W), dtype=bool),
            "foam_over_air_px": air_defect, "edge_bleed_px": 0, "max_geo_mm": 0.0,
            "footprint_pieces": 0, "total_pieces": 0, "spacer_layers": 0,
            "stack_height_mm": round(float(z_ceiling.max()), 2),
            "mount_host_layer": host_id, "strip_w_mm": 0.0,
            "pad_d_mm": 0.0, "dot_d_mm": 0.0, "min_pad_mm": 0.0, "min_exposed_setback_mm": None,
            "exposed_edge_violations": 0, "req_exposed_margin_mm": round(base_exposed_margin, 2),
            **_hybrid_fields(idx_i, bond_lbl, 0),
        })
        z_cum.append(_layer_z_from_host(host_id, bond_lbl, 0, idx_i))

    for i in range(1, len(masks_b2f)):
        m_i = masks_b2f[i].astype(bool)
        if eff_bondings[i] != "FOAM_TAPE":
            _record_flat_glue(i, m_i, eff_bondings[i])
            continue

        ov_prev = m_i & masks_b2f[i - 1].astype(bool) & solid_support
        ov_cum = m_i & solid_support
        m_area = max(1, int(m_i.sum()))
        prev_is_mp = (i - 1) in mp_set
        prev_is_centered = not _is_full_sheet_frame(masks_b2f[i - 1].astype(bool))
        use_cumulative = prev_is_mp or prev_is_centered or (
            (int(ov_prev.sum()) / float(m_area)) < 0.20 and int(ov_cum.sum()) > int(ov_prev.sum())
        )
        cand_ov = ov_cum if use_cumulative else ov_prev

        # Compute true max underlying physical ceiling Z across all meaningful (>= 1.0 mm^2) overlapping or
        # SVG-abutting regions (0.45 mm alignment/Potrace contour clearance prevents post-SVG 3D Z-collisions).
        r_zcol = max(1, int(round(0.45 * float(ppm))))
        k_zcol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_zcol + 1, 2 * r_zcol + 1))
        m_i_zcol = (cv2.dilate(m_i.astype(np.uint8), k_zcol) > 0) if m_i.any() else m_i
        ov_all = m_i_zcol & below_union
        z_peak = 0.0
        if ov_all.any():
            min_z_region_px = max(4, int(round(1.0 * float(ppm) * float(ppm))))
            z_bins = np.unique(np.round(z_ceiling[ov_all] * 20.0).astype(np.int32))
            for zb in z_bins[::-1]:
                zv = float(zb) / 20.0
                z_band = ov_all & (z_ceiling >= zv - 0.03)
                if int(z_band.sum()) < min_z_region_px:
                    continue
                n_zc, cc_zc, st_zc, _ = cv2.connectedComponentsWithStats(z_band.astype(np.uint8), connectivity=8)
                if n_zc > 1:
                    keep_zc = st_zc[:, cv2.CC_STAT_AREA] >= min_z_region_px
                    keep_zc[0] = False
                    if keep_zc.any():
                        # Restrict z_peak strictly to qualifying components at/below this level so rejected <1mm^2 specks never inflate it
                        qual_band = keep_zc[cc_zc] & (z_ceiling <= zv + 0.03)
                        z_peak = float(z_ceiling[qual_band].max()) if qual_band.any() else float(zv)
                        break
            if z_peak <= 0.0:
                _, z_peak = _largest_coplanar_plateau(ov_all, z_ceiling, tol_mm=COPLANAR_TOL_MM)

        # Strictly restrict foam support to ONE single coplanar solid plateau (<= +/-0.12mm tolerance).
        # For unframed centered heroes straddling multiple Z-heights (e.g. sailboat hull on Ocean + sails over Sky),
        # prefer the HIGHEST solid coplanar plateau first (sp=1, zero cliff/tower!) before falling back to largest area.
        # For full-sheet framed / MatFrame layers, prefer the HIGHEST full-perimeter coplanar rim plateau first so
        # outer rabbet support stays solid for subsequent filigree bezels rather than sinking onto L00 interior spandrels!
        ov_largest, sz_largest = _largest_coplanar_plateau(cand_ov, z_surface, tol_mm=COPLANAR_TOL_MM)
        is_framed_i = _is_full_sheet_frame(m_i)
        borders_hit_i = (
            int(m_i[:2, :].any())
            + int(m_i[-2:, :].any())
            + int(m_i[:, :2].any())
            + int(m_i[:, -2:].any())
        )
        plateau_cands: list[tuple[np.ndarray, float, str]] = []
        if (not is_framed_i) and cand_ov.any() and (z_peak - sz_largest) > COPLANAR_TOL_MM:
            min_plat_px = max(24, int(round(18.0 * float(ppm) * float(ppm))))
            z_bins_p = np.unique(np.round(z_surface[cand_ov] * 20.0).astype(np.int32))
            seen_z_p: list[float] = []
            for zb_p in z_bins_p[::-1]:
                zv_p = float(zb_p) / 20.0
                if any(abs(zv_p - sz_old) <= COPLANAR_TOL_MM for sz_old in seen_z_p):
                    continue
                pm_p = cand_ov & (np.abs(z_surface - zv_p) <= COPLANAR_TOL_MM)
                if int(pm_p.sum()) >= min_plat_px:
                    med_p = float(np.median(z_surface[pm_p]))
                    plateau_cands.append((pm_p, med_p, "coplanar"))
                    seen_z_p.append(med_p)
        elif is_framed_i and cand_ov.any():
            min_plat_px = max(24, int(round(18.0 * float(ppm) * float(ppm))))
            z_bins_p = np.unique(np.round(z_surface[cand_ov] * 20.0).astype(np.int32))
            seen_z_p: list[float] = []
            for zb_p in z_bins_p[::-1]:
                zv_p = float(zb_p) / 20.0
                if any(abs(zv_p - sz_old) <= COPLANAR_TOL_MM for sz_old in seen_z_p):
                    continue
                pm_p = cand_ov & (np.abs(z_surface - zv_p) <= COPLANAR_TOL_MM)
                if int(pm_p.sum()) >= min_plat_px and _is_full_sheet_frame(pm_p):
                    med_p = float(np.median(z_surface[pm_p]))
                    plateau_cands.append((pm_p, med_p, "coplanar"))
                    seen_z_p.append(med_p)
        if not any(abs(sz_largest - sz_p) <= COPLANAR_TOL_MM for _, sz_p, _ in plateau_cands):
            plateau_cands.append((ov_largest, sz_largest, "coplanar"))
        if is_framed_i and cand_ov.any() and not any(_is_full_sheet_frame(p_m) for p_m, _, _ in plateau_cands):
            plateau_cands.append((cand_ov, z_peak, "stepped_rabbet"))
        elif (not is_framed_i) and canon_style == "contour_relief" and cand_ov.any():
            for z_span_lim, z_mode in ((0.40, "zone_relief_040"), (0.75, "zone_relief_075")):
                pm_zr = cand_ov & (z_surface >= z_peak - z_span_lim)
                if pm_zr.any():
                    plateau_cands.append((pm_zr, z_peak, z_mode))
        if not plateau_cands:
            plateau_cands = [(ov_largest, sz_largest, "coplanar")]

        ov, support_z_target, cand_mode = plateau_cands[0]
        spacer_layers = 1
        if ov.any() and (z_peak - support_z_target) > COPLANAR_TOL_MM:
            spacer_layers = max(1, int(math.ceil((z_peak + foam_step_mm - support_z_target - 1e-6) / foam_step_mm)))

        edt_ov_mm = np.maximum(
            0.0,
            _fast_edt(np.pad(ov, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
        ) / float(ppm)
        edt_exposed_mm = _compute_exposed_edt_mm(masks_b2f, i, float(ppm), is_framed_i)
        m_ds = cv2.resize(m_i.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.15
        area_mm2_i = float(m_i.sum()) / max(float(ppm) * float(ppm), 1e-6)
        is_centered_cand = bool((not is_framed_i) and stack_has_frame and (not perimeter_only))
        block_interior_pads = bool(perimeter_only or is_framed_i or (stack_has_frame and not is_centered_cand))
        core_centers_6mm = None
        broad_core_6mm = None
        broad_core_ds = None
        if is_centered_cand:
            edt_self_mm = (
                np.maximum(
                    0.0,
                    _fast_edt(np.pad(m_i, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
                ) / float(ppm)
            )
            core_centers_6mm = edt_self_mm >= (3.0 - 1e-6)
            if area_mm2_i < 120.0 or not core_centers_6mm.any():
                # Too narrow (<6.0mm inscribed width) or small (<120mm^2) to conceal centered foam inside a framed shadowbox
                eff_bondings[i] = "FLAT_GLUE"
                _record_flat_glue(i, m_i, "FLAT_GLUE")
                continue
            broad_core_6mm = (
                (_fast_edt(~core_centers_6mm) / float(ppm)) <= (3.0 + 1e-6)
            ) & m_i
            broad_core_ds = (
                cv2.resize(broad_core_6mm.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.25
            )

        cantilever_limit = (
            max(float(max_cantilever_mm), min(68.0, 0.45 * max_dim_mm))
            if not is_framed_i
            else float(max_cantilever_mm)
        )

        def _eval_coverage(cur_strips, cur_foam_mask: np.ndarray, cur_seeds: list, cur_air: int, cur_bleed: int):
            gdist_c = _geodesic_bfs_dist_mm(m_ds, cur_seeds, ppm_ds) if cur_seeds else np.full((h_ds, w_ds), 999.0)
            unreach_c = int((m_ds & ~np.isfinite(gdist_c)).sum())
            fin_c = m_ds & np.isfinite(gdist_c)
            max_geo_c = float(gdist_c[fin_c].max()) if np.any(fin_c) else 999.0
            unreach_frac_c = float(unreach_c) / max(1.0, float(m_ds.sum()))
            perim_sides_c = {
                st.get("side")
                for st in cur_strips
                if st.get("side") in ("Top", "Bottom", "Left", "Right")
            }
            perim_ok_c = False
            if (
                len(perim_sides_c) >= 3
                and cur_foam_mask.any()
                and cur_air == 0
                and cur_bleed == 0
                and unreach_frac_c <= 0.08
                and np.any(fin_c)
            ):
                edt_to_foam_mm = _fast_edt(~cur_foam_mask) / float(ppm)
                euclid_max_mm = float(edt_to_foam_mm[m_i].max()) if m_i.any() else 999.0
                edt_ds_mm = cv2.resize(edt_to_foam_mm.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA)
                # Grant perimeter-bridge credit only when reachable pixels have low tortuosity (blocks floppy zigzag tendrils).
                # When all 4 outer sides of a framed shadowbox / LED sheet are bonded with 100% connectivity (unreach_c == 0),
                # waive interior aperture/artwork detours up to the sheet diagonal (still blocks coiled tendrils > diag).
                max_tort_excess = float((gdist_c[fin_c] - np.maximum(cantilever_limit, 1.8 * edt_ds_mm[fin_c] + 6.0)).max())
                waive_euclid = bool((perimeter_only or is_framed_i) and len(perim_sides_c) == 4)
                sheet_diag_mm = math.hypot(float(W), float(H)) / float(ppm)
                waive_framed_detour = bool(waive_euclid and unreach_c == 0 and max_geo_c <= sheet_diag_mm)
                if (max_tort_excess <= 0.0 or waive_framed_detour) and (waive_euclid or euclid_max_mm <= min(45.0, cantilever_limit)):
                    perim_ok_c = True
                    max_geo_c = min(max_geo_c, euclid_max_mm)
            # Closed-loop arch / two-end bridge support (e.g., die-cut sign-frame rail or window bezel):
            # A thin rail fixed at BOTH separated ends is 3x stiffer than an open 1-ended cantilever.
            if (
                (not perim_ok_c)
                and (not perimeter_only)
                and cur_foam_mask.any()
                and cur_air == 0
                and cur_bleed == 0
                and unreach_c == 0
                and np.any(fin_c)
                and max_geo_c > cantilever_limit
            ):
                edt_to_foam_mm = _fast_edt(~cur_foam_mask) / float(ppm)
                euclid_max_mm = float(edt_to_foam_mm[m_i].max()) if m_i.any() else 999.0
                sheet_diag_mm = math.hypot(float(W), float(H)) / float(ppm)
                over_c = fin_c & (gdist_c > cantilever_limit)
                over_frac_c = float(over_c.sum()) / max(1.0, float(fin_c.sum()))
                if (
                    euclid_max_mm <= cantilever_limit
                    and max_geo_c <= min(1.75 * cantilever_limit, 0.85 * sheet_diag_mm)
                    and over_frac_c <= 0.15
                ):
                    near_over = fin_c & (gdist_c > 0.70 * cantilever_limit)
                    core_ok = fin_c & (gdist_c <= 0.70 * cantilever_limit)
                    n_no, cc_no = cv2.connectedComponents(near_over.astype(np.uint8), connectivity=8)
                    all_bridged = True
                    min_anchor_sep_mm = 0.40 * cantilever_limit
                    for cid_no in range(1, n_no):
                        comp_no = cc_no == cid_no
                        if not (comp_no & over_c).any():
                            continue
                        attach = (cv2.dilate(comp_no.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & core_ok
                        n_att, _, _, cent_att = cv2.connectedComponentsWithStats(attach.astype(np.uint8), connectivity=8)
                        max_sep_mm = 0.0
                        if n_att >= 3:
                            for a1 in range(1, n_att):
                                for a2 in range(a1 + 1, n_att):
                                    d_mm = math.hypot(
                                        float(cent_att[a1][0]) - float(cent_att[a2][0]),
                                        float(cent_att[a1][1]) - float(cent_att[a2][1]),
                                    ) / float(ppm_ds)
                                    if d_mm > max_sep_mm:
                                        max_sep_mm = d_mm
                        if n_att < 3 or max_sep_mm < min_anchor_sep_mm:
                            all_bridged = False
                            break
                    if all_bridged:
                        perim_ok_c = True
                        max_geo_c = min(max_geo_c, euclid_max_mm)
            # Centered foam hero with solidly supported broad core (>=6mm) and sleek slender protrusions (<6mm, e.g., sailboat mast/spars):
            # never demote to FLAT_GLUE merely because thin un-tapable masts/rigging extend past cantilever_limit.
            if (
                (not perim_ok_c)
                and is_centered_cand
                and broad_core_ds is not None
                and cur_foam_mask.any()
                and cur_air == 0
                and cur_bleed == 0
                and unreach_c == 0
                and np.any(fin_c)
                and max_geo_c > cantilever_limit
            ):
                core_fin = fin_c & broad_core_ds
                core_max_geo = float(gdist_c[core_fin].max()) if np.any(core_fin) else 0.0
                edt_to_foam_mm = _fast_edt(~cur_foam_mask) / float(ppm)
                euclid_max_mm = float(edt_to_foam_mm[m_i].max()) if m_i.any() else 999.0
                core_euclid_mm = float(edt_to_foam_mm[broad_core_6mm].max()) if (broad_core_6mm is not None and broad_core_6mm.any()) else 0.0
                sheet_diag_mm = math.hypot(float(W), float(H)) / float(ppm)
                if (
                    (core_max_geo <= cantilever_limit or core_euclid_mm <= cantilever_limit)
                    and euclid_max_mm <= min(115.0, 0.80 * sheet_diag_mm)
                ):
                    perim_ok_c = True
                    max_geo_c = min(max_geo_c, max(min(core_max_geo, core_euclid_mm), min(cantilever_limit, euclid_max_mm)))
            return gdist_c, unreach_frac_c, max_geo_c, perim_ok_c

        def _seeds_from_mask(mask_b: np.ndarray) -> list:
            if not mask_b.any():
                return []
            mask_ds = cv2.resize(mask_b.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.25
            ys_m, xs_m = np.where(mask_ds)
            return list(zip(ys_m.tolist(), xs_m.tolist()))

        def _place_for_spacer(sp_n: int):
            # Scale setback gently with stacked spacer height to prevent oblique visual side-bleed,
            # while enforcing both hidden-edge clearance (edt_ov_mm / edt_border_mm) and true 45-deg
            # oblique exposed-edge setback (edt_exposed_mm >= base_exposed_margin).
            # On framed shadowbox/lightbox sheets (>=120mm, e.g. 5x7", 6x6", 8x8" bezels over a 5.0mm interior rabbet),
            # allow 0.95mm hidden outer-rabbet margin so 3.0mm perimeter strips fit cleanly (0.95 + 3.0 + 0.95 = 4.90 <= 5.0mm).
            large_framed_rabbet = bool(
                (is_framed_i or (stack_has_frame and borders_hit_i >= 3))
                and max_dim_mm >= 120.0
                and float(margin_mm) <= 1.0 + 1e-6
            )
            layer_hidden_margin = 0.95 if large_framed_rabbet else base_hidden_margin
            sp_extra = (0.30 * min(sp_n - 1, 5)) if sp_n > 1 else 0.0
            desired_hm = layer_hidden_margin + sp_extra
            desired_em = base_exposed_margin + sp_extra
            strip_edt_mm = np.minimum(edt_ov_mm, edt_border_mm) if edt_border_mm is not None else edt_ov_mm

            strip_cands: list[tuple[float, float, float]] = [(desired_hm, desired_em, eff_strip_pref)]
            if sp_n > 1:
                rel_hm = max(layer_hidden_margin, min(desired_hm, 1.8))
                rel_em = max(base_exposed_margin, min(desired_em, base_exposed_margin + 0.6))
                if (rel_hm, rel_em, eff_strip_pref) not in strip_cands:
                    strip_cands.append((rel_hm, rel_em, eff_strip_pref))
                if (layer_hidden_margin, base_exposed_margin, eff_strip_pref) not in strip_cands:
                    strip_cands.append((layer_hidden_margin, base_exposed_margin, eff_strip_pref))
            if eff_strip_pref > 2.5 + 1e-6:
                if (sp_n > 1 or cand_mode.startswith("zone_relief")) and (desired_hm, desired_em, 2.5) not in strip_cands:
                    strip_cands.append((desired_hm, desired_em, 2.5))
                if (layer_hidden_margin, base_exposed_margin, 2.5) not in strip_cands:
                    strip_cands.append((layer_hidden_margin, base_exposed_margin, 2.5))
            if cand_mode == "stepped_rabbet":
                if (0.25, base_exposed_margin, 2.5) not in strip_cands:
                    strip_cands.append((0.25, base_exposed_margin, 2.5))

            def _make_safe_strip(cand_hm: float, cand_em: float, cand_sw: float, apply_core: bool = True) -> np.ndarray:
                hm_buf = 0.01 if large_framed_rabbet else 0.12
                cs = (
                    (strip_edt_mm >= (cand_hm + 0.5 * cand_sw + hm_buf))
                    & (edt_exposed_mm >= (cand_em + 0.5 * cand_sw + 0.12))
                )
                if not cs.any():
                    cs = (
                        (strip_edt_mm >= (cand_hm + 0.5 * cand_sw - 0.05))
                        & (edt_exposed_mm >= (cand_em + 0.5 * cand_sw - 0.05))
                    )
                if apply_core and is_centered_cand and core_centers_6mm is not None:
                    cs = cs & core_centers_6mm
                return cs

            def _cand_violates(
                cand_b: np.ndarray,
                cand_corners: list[tuple[float, float]],
                cand_oob: bool,
                cur_hm: float,
                cur_em: float,
                cur_strip_u8: np.ndarray,
                apply_core: bool = True,
                step_z_tol: Optional[float] = None,
            ) -> bool:
                if cand_oob or not cand_b.any():
                    return True
                if cand_mode == "stepped_rabbet":
                    if (cand_b & ~solid_support).any():
                        return True
                    z_vals_cb = z_surface[cand_b]
                    z_tol_v = float(step_z_tol) if step_z_tol is not None else (2.0 * COPLANAR_TOL_MM + 1e-5)
                    if float(z_vals_cb.max() - z_vals_cb.min()) > z_tol_v:
                        return True
                if apply_core and is_centered_cand and broad_core_6mm is not None and (cand_b & ~broad_core_6mm).any():
                    return True
                if (
                    (cand_b & ~ov).any()
                    or (cand_b & (edt_ov_mm < cur_hm - 1e-6)).any()
                    or (cand_b & (edt_exposed_mm < cur_em - 1e-6)).any()
                    or (
                        opaque_border_b is not None
                        and ((cand_b & ~opaque_border_b).any() or (cand_b & (edt_border_mm < cur_hm - 1e-6)).any())
                    )
                    or (cand_b & (cur_strip_u8 > 0)).any()
                ):
                    return True
                for kx, ky in cand_corners:
                    if _bilinear_sample(strip_edt_mm, kx, ky) < cur_hm - 1e-6:
                        return True
                    if _bilinear_sample(edt_exposed_mm, kx, ky) < cur_em - 1e-6:
                        return True
                return False

            eff_hm = desired_hm
            eff_em = desired_em
            eff_sw = eff_strip_pref
            safe_strip = np.zeros((H, W), dtype=bool)
            w_spx = max(1, int(np.floor(eff_sw * ppm)))
            p_strips: list[dict] = []
            p_pads: list[dict] = []
            strip_u8 = np.zeros((H, W), dtype=np.uint8)
            pad_u8 = np.zeros((H, W), dtype=np.uint8)
            best_perim_sides = 0

            def _make_pad_dict(p1_pt: tuple[int, int], p2_pt: tuple[int, int], w_mm_v: float, l_mm_v: float) -> dict:
                cx_px = 0.5 * (float(p1_pt[0]) + float(p2_pt[0]))
                cy_px = 0.5 * (float(p1_pt[1]) + float(p2_pt[1]))
                w_r = round(float(w_mm_v), 1)
                l_r = round(float(l_mm_v), 1)
                is_v = abs(float(p2_pt[0]) - float(p1_pt[0])) < abs(float(p2_pt[1]) - float(p1_pt[1]))
                box_w = w_r if is_v else l_r
                box_h = l_r if is_v else w_r
                cx_m = round((cx_px + 0.5) / float(ppm), 2)
                cy_m = round((cy_px + 0.5) / float(ppm), 2)
                return {
                    "side": "Pad",
                    "p1": p1_pt,
                    "p2": p2_pt,
                    "width_mm": w_r,
                    "len_mm": l_r,
                    "w_mm": box_w,
                    "h_mm": box_h,
                    "cx_mm": cx_m,
                    "cy_mm": cy_m,
                    "x_mm": round(cx_m - 0.5 * box_w, 2),
                    "y_mm": round(cy_m - 0.5 * box_h, 2),
                    "r_mm": round(0.5 * min(w_r, l_r), 2),
                }

            # Phase A: Perimeter rim strips (Top/Bottom/Left/Right).
            # On framed shadowboxes/lightboxes, hug the hidden outer rabbet rim (prefer_last) and keep >=2.5mm
            # clear of inner aperture/filigree cutouts; on unframed die-cuts, center away from exposed outer edges.
            use_core_phase_a = not (stack_has_frame and borders_hit_i >= 3)
            for cand_hm, cand_em, cand_sw in strip_cands:
                cand_safe = _make_safe_strip(cand_hm, cand_em, cand_sw, apply_core=use_core_phase_a)
                if not cand_safe.any():
                    continue
                cand_w_spx = max(1, int(np.floor(cand_sw * ppm)))
                cand_strips = []
                cand_strip_u8 = np.zeros((H, W), dtype=np.uint8)
                bands = [
                    ("Top", cand_safe[:bm, :], True, 0, 0, False, float(W) / float(ppm)),
                    ("Bottom", cand_safe[H - bm:, :], True, 0, H - bm, True, float(W) / float(ppm)),
                    ("Left", cand_safe[:, :bm], False, 0, 0, False, float(H) / float(ppm)),
                    ("Right", cand_safe[:, W - bm:], False, W - bm, 0, True, float(H) / float(ppm)),
                ]
                pad_k_sz = max(3, 2 * cand_w_spx + max(3, int(round(1.0 * ppm))))
                pad_strip_k = np.ones((pad_k_sz, pad_k_sz), np.uint8)
                for bname, bmask, horiz, ox, oy, pref_last, side_span_mm in bands:
                    eff_bmask = bmask.copy()
                    bh_b, bw_b = eff_bmask.shape
                    if cand_strip_u8.any():
                        pad_tr = cv2.dilate(cand_strip_u8, pad_strip_k) > 0
                        eff_bmask &= ~pad_tr[oy:oy + bh_b, ox:ox + bw_b]
                    b_score = None if is_framed_i else edt_exposed_mm[oy:oy + bh_b, ox:ox + bw_b]
                    b_pref_last = pref_last if (is_framed_i or (stack_has_frame and borders_hit_i >= 3)) else False
                    seg = None
                    seg_local_z = None
                    step_tol_used = None
                    if cand_mode == "stepped_rabbet":
                        band_z = z_surface[oy:oy + bh_b, ox:ox + bw_b]
                        z_bins_b = np.unique(np.round(band_z[eff_bmask] * 20.0).astype(np.int32)) if eff_bmask.any() else np.array([], dtype=np.int32)
                        seen_zb: list[float] = []
                        tol_passes = (0.0, 0.40, 0.75) if canon_style == "contour_relief" else (0.0,)
                        for rel_span in tol_passes:
                            if seg is not None:
                                break
                            cur_step_tol = (2.0 * COPLANAR_TOL_MM + 1e-5) if rel_span <= 0.0 else (rel_span + COPLANAR_TOL_MM + 1e-5)
                            seen_zb.clear()
                            for zb_b in z_bins_b[::-1]:
                                zv_b = float(zb_b) / 20.0
                                if any(abs(zv_b - zo) <= COPLANAR_TOL_MM for zo in seen_zb):
                                    continue
                                seen_zb.append(zv_b)
                                if rel_span <= 0.0:
                                    co_bmask = eff_bmask & (np.abs(band_z - zv_b) <= COPLANAR_TOL_MM)
                                else:
                                    co_bmask = eff_bmask & (band_z >= zv_b - rel_span) & (band_z <= zv_b + COPLANAR_TOL_MM)
                                cand_seg_b = _best_strip_segment(co_bmask, min_len_px, horizontal=horiz, prefer_last=b_pref_last, score_map=b_score)
                                if cand_seg_b is None:
                                    cand_seg_b = _best_strip_segment(co_bmask, min_len_sub_px, horizontal=horiz, prefer_last=b_pref_last)
                                if cand_seg_b is None and (not perimeter_only):
                                    cand_seg_b = _best_strip_segment(co_bmask, min_len_rail_px, horizontal=horiz, prefer_last=b_pref_last)
                                if cand_seg_b is not None:
                                    (tx1, ty1), (tx2, ty2), tlpx = cand_seg_b
                                    tp1, tp2 = (tx1 + ox, ty1 + oy), (tx2 + ox, ty2 + oy)
                                    tlen_mm = round(tlpx / float(ppm), 1)
                                    tu8, tcorn, toob = _strip_rect_mask_and_corners(H, W, tp1, tp2, cand_sw, tlen_mm, float(ppm))
                                    if not _cand_violates(tu8.astype(bool), tcorn, toob, cand_hm, cand_em, cand_strip_u8, apply_core=use_core_phase_a, step_z_tol=cur_step_tol):
                                        if seg is None or tlpx > seg[2]:
                                            seg = cand_seg_b
                                            seg_local_z = zv_b
                                            step_tol_used = cur_step_tol
                    else:
                        seg = _best_strip_segment(eff_bmask, min_len_px, horizontal=horiz, prefer_last=b_pref_last, score_map=b_score)
                        if seg is None and (is_framed_i or cand_mode.startswith("zone_relief")):
                            seg = _best_strip_segment(eff_bmask, min_len_sub_px, horizontal=horiz, prefer_last=b_pref_last)
                        if seg is None and (is_framed_i or cand_mode.startswith("zone_relief")) and (not perimeter_only):
                            seg = _best_strip_segment(eff_bmask, min_len_rail_px, horizontal=horiz, prefer_last=b_pref_last)
                    if seg is not None:
                        (x1, y1), (x2, y2), lpx = seg
                        p1, p2 = (x1 + ox, y1 + oy), (x2 + ox, y2 + oy)
                        len_mm_val = round(lpx / float(ppm), 1)
                        cand_u8, cand_corners, cand_oob = _strip_rect_mask_and_corners(
                            H, W, p1, p2, cand_sw, len_mm_val, float(ppm),
                        )
                        cand_b = cand_u8.astype(bool)
                        if _cand_violates(cand_b, cand_corners, cand_oob, cand_hm, cand_em, cand_strip_u8, apply_core=use_core_phase_a, step_z_tol=step_tol_used):
                            continue
                        cand_strip_u8 |= cand_u8
                        st_dict_a = {
                            "side": bname, "p1": p1, "p2": p2,
                            "len_mm": len_mm_val, "width_mm": round(cand_sw, 1),
                        }
                        if cand_mode == "stepped_rabbet" and cand_b.any():
                            med_sb = float(np.median(z_surface[cand_b]))
                            sp_sb = max(1, int(math.ceil((z_peak + foam_step_mm - med_sb - 1e-6) / foam_step_mm))) if (z_peak - med_sb) > COPLANAR_TOL_MM else 1
                            if sp_sb > 1:
                                st_dict_a["spacer_layers"] = int(sp_sb)
                        cand_strips.append(st_dict_a)
                        # On filigree-split framed sides where a motif interrupts the rim (<62% span),
                        # add one companion perimeter segment on the opposite end so both corners stay rigid.
                        if (is_framed_i or (stack_has_frame and borders_hit_i >= 3)) and (not perimeter_only) and len_mm_val < 0.62 * side_span_mm:
                            eff_bmask2 = bmask.copy()
                            pad_tr2 = cv2.dilate(cand_strip_u8, pad_strip_k) > 0
                            eff_bmask2 &= ~pad_tr2[oy:oy + bh_b, ox:ox + bw_b]
                            dist_from_s = _fast_edt(~(cand_strip_u8 > 0))[oy:oy + bh_b, ox:ox + bw_b]
                            seg2 = _best_strip_segment(
                                eff_bmask2, min_len_sub_px, horizontal=horiz, prefer_last=b_pref_last, score_map=dist_from_s
                            )
                            if seg2 is None:
                                seg2 = _best_strip_segment(
                                    eff_bmask2, min_len_rail_px, horizontal=horiz, prefer_last=b_pref_last, score_map=dist_from_s
                                )
                            if seg2 is not None:
                                (x21, y21), (x22, y22), lpx2 = seg2
                                p21, p22 = (x21 + ox, y21 + oy), (x22 + ox, y22 + oy)
                                len2_mm = round(lpx2 / float(ppm), 1)
                                u8_2, corners_2, oob_2 = _strip_rect_mask_and_corners(
                                    H, W, p21, p22, cand_sw, len2_mm, float(ppm),
                                )
                                if not _cand_violates(u8_2.astype(bool), corners_2, oob_2, cand_hm, cand_em, cand_strip_u8, apply_core=use_core_phase_a, step_z_tol=step_tol_used):
                                    cand_strip_u8 |= u8_2
                                    cand_strips.append({
                                        "side": bname, "p1": p21, "p2": p22,
                                        "len_mm": len2_mm, "width_mm": round(cand_sw, 1),
                                    })
                if cand_strips:
                    n_sides_c = len({st["side"] for st in cand_strips})
                    if perimeter_only or is_framed_i:
                        if n_sides_c > best_perim_sides:
                            eff_hm, eff_em, eff_sw, safe_strip, w_spx = cand_hm, cand_em, cand_sw, cand_safe, cand_w_spx
                            p_strips = cand_strips
                            strip_u8 = cand_strip_u8
                            best_perim_sides = n_sides_c
                        if best_perim_sides == 4:
                            break
                    else:
                        eff_hm, eff_em, eff_sw, safe_strip, w_spx = cand_hm, cand_em, cand_sw, cand_safe, cand_w_spx
                        p_strips = cand_strips
                        strip_u8 = cand_strip_u8
                        best_perim_sides = n_sides_c
                        break

            # PERIMETER-FIRST CHECK (before Phase B & Phase C!):
            # Framed shadowboxes/lightboxes with 4 clean perimeter strips bridging the sheet need ZERO interior pads/dots!
            need_more_support = True
            if p_strips:
                cur_mask_a = strip_u8.astype(bool)
                _, cur_unr_a, cur_geo_a, cur_pok_a = _eval_coverage(
                    p_strips, cur_mask_a, _seeds_from_mask(cur_mask_a), 0, 0
                )
                if cur_unr_a <= 0.08 and (cur_pok_a or cur_geo_a <= min(34.0, cantilever_limit)):
                    need_more_support = False

            # Phase B: Interior spine strips (strictly skipped on perimeter_only, framed outer/sheet layers,
            # or when perimeter already bridges sheet!). Placed on unframed die-cuts & centered foam heroes.
            if need_more_support and (not block_interior_pads) and (sp_n > 2 or not is_framed_i or not p_strips):
                tier_list = [(eff_hm, eff_em, eff_sw)] if p_strips else strip_cands
                min_lens_b = (12.0, 6.0, 4.0) if sp_n > 2 else ((12.0, 6.0) if is_centered_cand else (12.0,))
                for cand_hm, cand_em, cand_sw in tier_list:
                    cand_safe = safe_strip if p_strips else _make_safe_strip(cand_hm, cand_em, cand_sw)
                    if not cand_safe.any():
                        continue
                    cand_w_spx = w_spx if p_strips else max(1, int(np.floor(cand_sw * ppm)))
                    cand_strips = list(p_strips)
                    cand_pads_b = list(p_pads)
                    cand_strip_u8 = strip_u8.copy()
                    cand_pad_u8_b = pad_u8.copy()
                    added_any = False

                    for min_len_mm in min_lens_b:
                        min_plaque_strip_px = max(3, int(round(min_len_mm * ppm)))
                        for _ in range(3 if cand_mode.startswith("zone_relief") else 2):
                            cur_occ_b = cand_strip_u8 | cand_pad_u8_b
                            rem_strip = cand_safe.copy()
                            if cur_occ_b.any():
                                sep_b = max(2 * cand_w_spx + 5, int(round(20.0 * float(ppm))))
                                rem_strip &= ~(
                                    cv2.dilate(cur_occ_b, np.ones((sep_b, sep_b), np.uint8)) > 0
                                )
                                sc_map = _fast_edt(~(cur_occ_b > 0))
                            else:
                                sc_map = np.minimum(strip_edt_mm, edt_exposed_mm)
                            seg_h = _best_strip_segment(rem_strip, min_plaque_strip_px, horizontal=True, score_map=sc_map)
                            seg_v = _best_strip_segment(rem_strip, min_plaque_strip_px, horizontal=False, score_map=sc_map)
                            if seg_h is None and seg_v is None:
                                break
                            seg_in = seg_v if (seg_v is not None and (seg_h is None or seg_v[2] > seg_h[2])) else seg_h
                            p1, p2, lpx = seg_in
                            len_mm_val = round(lpx / float(ppm), 1)
                            cand_u8, cand_corners, cand_oob = _strip_rect_mask_and_corners(
                                H, W, p1, p2, cand_sw, len_mm_val, float(ppm),
                            )
                            cand_b = cand_u8.astype(bool)
                            if _cand_violates(cand_b, cand_corners, cand_oob, cand_hm, cand_em, cur_occ_b):
                                break
                            cand_strip_u8 |= cand_u8
                            cand_strips.append({
                                "side": "Center", "p1": p1, "p2": p2,
                                "len_mm": len_mm_val, "width_mm": round(cand_sw, 1),
                            })
                            added_any = True
                            cur_mask = (cand_strip_u8 | cand_pad_u8_b).astype(bool)
                            _, c_unr, c_geo, c_pok = _eval_coverage(
                                cand_strips, cur_mask, _seeds_from_mask(cur_mask), 0, 0
                            )
                            stop_thr = cantilever_limit if p_strips else min(34.0, cantilever_limit)
                            if c_unr <= 0.08 and (c_geo <= stop_thr or c_pok):
                                break
                        if added_any:
                            break

                    # Compact stacked rectangular foam pad fallback for elevated sp_n > 2 (>=2.5mm wide; >=3.5mm pads on centered heroes)
                    if sp_n > 2 and (not block_interior_pads) and not cand_strips and not cand_pads_b:
                        edt_s = np.where(cand_safe, np.minimum(strip_edt_mm, edt_exposed_mm), -1.0)
                        cy_b, cx_b = divmod(int(np.argmax(edt_s)), W)
                        pad_cands: list[tuple[float, float, bool, bool]] = []
                        if is_centered_cand:
                            pad_cands.append((3.5, 3.5, True, True))
                            if cand_sw >= 2.5 - 1e-6:
                                pad_cands.append((cand_sw, max(4.0, cand_sw), True, False))
                                pad_cands.append((cand_sw, max(4.0, cand_sw), False, False))
                        else:
                            if cand_sw < 3.4:
                                pad_cands.append((cand_sw, round(max(cand_sw, 3.5), 1), True, True))
                                pad_cands.append((cand_sw, round(max(cand_sw, 3.5), 1), False, True))
                            pad_cands.append((cand_sw, round(cand_sw, 1), True, True))
                        cur_occ_b = cand_strip_u8 | cand_pad_u8_b
                        for p_wid_mm, pad_len_mm, is_horiz, as_pad in pad_cands:
                            half_span = max(0, int(math.floor(0.5 * (pad_len_mm * float(ppm) - 1.0))))
                            if is_horiz:
                                p1 = (max(0, cx_b - half_span), cy_b)
                                p2 = (min(W - 1, cx_b + half_span), cy_b)
                            else:
                                p1 = (cx_b, max(0, cy_b - half_span))
                                p2 = (cx_b, min(H - 1, cy_b + half_span))
                            cand_u8, cand_corners, cand_oob = _strip_rect_mask_and_corners(
                                H, W, p1, p2, p_wid_mm, pad_len_mm, float(ppm),
                            )
                            cand_b = cand_u8.astype(bool)
                            if not _cand_violates(cand_b, cand_corners, cand_oob, cand_hm, cand_em, cur_occ_b):
                                if as_pad:
                                    cand_pad_u8_b |= cand_u8
                                    cand_pads_b.append(_make_pad_dict(p1, p2, p_wid_mm, pad_len_mm))
                                else:
                                    cand_strip_u8 |= cand_u8
                                    cand_strips.append({
                                        "side": "Center", "p1": p1, "p2": p2,
                                        "len_mm": round(pad_len_mm, 1), "width_mm": round(p_wid_mm, 1),
                                    })
                                added_any = True
                                break

                    if added_any:
                        if p_strips or p_pads:
                            eff_hm = min(eff_hm, cand_hm)
                            eff_em = min(eff_em, cand_em)
                        else:
                            eff_hm, eff_em = cand_hm, cand_em
                        eff_sw, safe_strip, w_spx = cand_sw, cand_safe, cand_w_spx
                        p_strips = cand_strips
                        p_pads = cand_pads_b
                        strip_u8 = cand_strip_u8
                        pad_u8 = cand_pad_u8_b
                        break

                if p_strips or p_pads:
                    cur_mask_b = (strip_u8 | pad_u8).astype(bool)
                    _, cur_unr_b, cur_geo_b, cur_pok_b = _eval_coverage(
                        p_strips, cur_mask_b, _seeds_from_mask(cur_mask_b), 0, 0
                    )
                    if cur_unr_b <= 0.08 and (cur_pok_b or cur_geo_b <= min(34.0, cantilever_limit)):
                        need_more_support = False

            # Phase C: Human-handleable mini foam squares (>=4.0mm primary, >=3.2mm fallback; ZERO 1.6mm confetti!).
            # Strictly skipped on outer MatFrame / full-sheet framed layers, non-centered-hero layers inside a framed stack,
            # perimeter_only (LED), sp_n > 2, or when perimeter/interior strips already stabilize the sheet!
            eff_max_pads = 0 if (block_interior_pads or sp_n > 2 or not need_more_support) else int(max_dots)
            if eff_max_pads > 0:
                ys_m_bb, xs_m_bb = np.where(m_i)
                piece_span_mm = (
                    max(
                        int(xs_m_bb.max() - xs_m_bb.min() + 1),
                        int(ys_m_bb.max() - ys_m_bb.min() + 1),
                    ) / float(ppm)
                    if len(ys_m_bb) > 0
                    else 0.0
                )
                if is_centered_cand:
                    # Centered foam heroes in framed shadowboxes strictly require >=3.5mm concealed pads (ZERO <3.5mm micro-pads!)
                    pad_sizes = [max(3.5, eff_pad_pref)]
                    if pad_sizes[0] > 3.5 + 1e-6:
                        pad_sizes.append(3.5)
                else:
                    pad_sizes = [eff_pad_pref]
                    if eff_pad_pref > 3.5 + 1e-6:
                        pad_sizes.append(3.5)
                    if eff_pad_pref > 3.2 + 1e-6:
                        pad_sizes.append(3.2)
                pad_cands_c: list[tuple[float, float, float]] = []
                for pd_mm in pad_sizes:
                    if p_strips or p_pads:
                        pad_cands_c.append((eff_hm, eff_em, pd_mm))
                        if sp_n > 1 and (layer_hidden_margin, base_exposed_margin, pd_mm) not in pad_cands_c:
                            pad_cands_c.append((layer_hidden_margin, base_exposed_margin, pd_mm))
                    else:
                        pad_cands_c.append((desired_hm, desired_em, pd_mm))
                        if sp_n > 1 and (layer_hidden_margin, base_exposed_margin, pd_mm) not in pad_cands_c:
                            pad_cands_c.append((layer_hidden_margin, base_exposed_margin, pd_mm))

                placed_u8 = (strip_u8 | pad_u8).copy()
                base_strip_ds = (
                    cv2.resize(placed_u8.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.25
                    if placed_u8.any()
                    else np.zeros((h_ds, w_ds), dtype=bool)
                )
                ys_bs, xs_bs = np.where(base_strip_ds)
                base_seeds_c = list(zip(ys_bs.tolist(), xs_bs.tolist()))

                rem_pads = eff_max_pads
                for cand_hm, cand_em, cand_pd in pad_cands_c:
                    if rem_pads <= 0:
                        break
                    # Axis-aligned half-width filter (every candidate is verified on all pixels + 4 corners via _cand_violates!)
                    cand_safe_pad = (
                        (strip_edt_mm >= (cand_hm + 0.5 * cand_pd + 0.02))
                        & (edt_exposed_mm >= (cand_em + 0.5 * cand_pd + 0.02))
                    )
                    if is_centered_cand and core_centers_6mm is not None:
                        cand_safe_pad &= core_centers_6mm
                    if not cand_safe_pad.any():
                        continue
                    if cand_pd <= 3.3 or not (p_strips or p_pads):
                        safe_pad_ds = cv2.resize(cand_safe_pad.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) > 0.0
                    else:
                        safe_pad_ds = cv2.resize(cand_safe_pad.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.25
                    cand_seeds = list(base_seeds_c)
                    occ = ndimage.binary_dilation(base_strip_ds, iterations=min_pad_sep_ds // 2) if cand_seeds else np.zeros((h_ds, w_ds), dtype=bool)
                    cand_pads = []
                    cand_pad_only_u8 = pad_u8.copy()
                    cand_all_u8 = placed_u8.copy()
                    pad_sep_px = max(2, int(round(max(16.0, 3.0 * cand_pd) * ppm_ds)))

                    def _try_add_pad_full(cx_pt: int, cy_pt: int) -> bool:
                        if not cand_safe_pad[cy_pt, cx_pt]:
                            return False
                        u8_p, corners_p, oob_p = _strip_rect_mask_and_corners(
                            H, W, (cx_pt, cy_pt), (cx_pt, cy_pt), cand_pd, cand_pd, float(ppm),
                        )
                        pb = u8_p.astype(bool)
                        if _cand_violates(pb, corners_p, oob_p, cand_hm, cand_em, cand_all_u8):
                            return False
                        np.bitwise_or(cand_pad_only_u8, u8_p, out=cand_pad_only_u8)
                        np.bitwise_or(cand_all_u8, u8_p, out=cand_all_u8)
                        cand_pads.append(_make_pad_dict((cx_pt, cy_pt), (cx_pt, cy_pt), cand_pd, cand_pd))
                        sx_p = min(w_ds - 1, max(0, int(round((cx_pt + 0.5) * w_ds / float(W) - 0.5))))
                        sy_p = min(h_ds - 1, max(0, int(round((cy_pt + 0.5) * h_ds / float(H) - 0.5))))
                        cand_seeds.append((sy_p, sx_p))
                        occ[max(0, sy_p - pad_sep_px):sy_p + pad_sep_px + 1,
                            max(0, sx_p - pad_sep_px):sx_p + pad_sep_px + 1] = True
                        return True

                    def _try_add_pad(sy_pt: int, sx_pt: int) -> bool:
                        cx, cy = _ds_to_full(sx_pt, sy_pt, w_ds, h_ds, W, H)
                        if _try_add_pad_full(cx, cy):
                            return True
                        x0_b = max(0, int(math.floor(float(sx_pt) * float(W) / float(w_ds))))
                        x1_b = min(W, int(math.ceil(float(sx_pt + 1) * float(W) / float(w_ds))))
                        y0_b = max(0, int(math.floor(float(sy_pt) * float(H) / float(h_ds))))
                        y1_b = min(H, int(math.ceil(float(sy_pt + 1) * float(H) / float(h_ds))))
                        sub_ok = cand_safe_pad[y0_b:y1_b, x0_b:x1_b]
                        if sub_ok.any():
                            sub_sc = np.where(
                                sub_ok,
                                np.minimum(strip_edt_mm[y0_b:y1_b, x0_b:x1_b], edt_exposed_mm[y0_b:y1_b, x0_b:x1_b]),
                                -1.0,
                            )
                            dy_b, dx_b = divmod(int(np.argmax(sub_sc)), sub_ok.shape[1])
                            return _try_add_pad_full(x0_b + dx_b, y0_b + dy_b)
                        return False

                    if not cand_seeds:
                        ys_0, xs_0 = np.where(cand_safe_pad)
                        if len(ys_0) > 0:
                            sc_0 = np.minimum(strip_edt_mm[ys_0, xs_0], edt_exposed_mm[ys_0, xs_0])
                            order_0 = np.argsort(sc_0)[::-1]
                            if len(order_0) > 512:
                                step_0 = max(1, (len(order_0) - 256) // 256)
                                order_0 = np.concatenate([order_0[:256], order_0[256::step_0][:256]])
                            for idx_0 in order_0:
                                if _try_add_pad_full(int(xs_0[idx_0]), int(ys_0[idx_0])):
                                    break

                    # Anti-spin 2-point stability for pad-only die-cut pieces (prevent 1-point rotational pivot)
                    if (
                        len(p_strips) == 0
                        and (len(p_pads) + len(cand_pads)) == 1
                        and len(cand_pads) < rem_pads
                        and piece_span_mm >= 18.0
                    ):
                        cx0, cy0 = (cand_pads[0] if cand_pads else p_pads[0])["p1"]
                        ys_d, xs_d = np.where(cand_safe_pad)
                        if len(ys_d) > 0:
                            dists_px = np.hypot(xs_d - cx0, ys_d - cy0)
                            min_sep_px = max(6.0, 1.6 * cand_pd) * float(ppm)
                            far_mask = dists_px >= min_sep_px
                            if np.any(far_mask):
                                ys_f = ys_d[far_mask]
                                xs_f = xs_d[far_mask]
                                ds_f = dists_px[far_mask]
                                order_f = np.argsort(ds_f)[::-1]
                                if len(order_f) > 1024:
                                    step_f = max(1, (len(order_f) - 512) // 512)
                                    order_f = np.concatenate([order_f[:512], order_f[512::step_f][:512]])
                                for idx_f in order_f:
                                    if _try_add_pad_full(int(xs_f[idx_f]), int(ys_f[idx_f])):
                                        break

                    max_pad_iters = max(48, rem_pads * 8)
                    pad_iters = 0
                    stop_geo_c = min(38.0, cantilever_limit)
                    min_pick_geo_c = min(28.0, 0.70 * cantilever_limit)
                    while len(cand_pads) < rem_pads and cand_seeds and pad_iters < max_pad_iters:
                        pad_iters += 1
                        gdist = _geodesic_bfs_dist_mm(m_ds, cand_seeds, ppm_ds)
                        fin = m_ds & np.isfinite(gdist)
                        if np.any(fin) and float(gdist[fin].max()) <= stop_geo_c:
                            break
                        cand = safe_pad_ds & np.isfinite(gdist) & ~occ
                        if not np.any(cand):
                            break
                        vals = np.where(cand, gdist, -1.0)
                        sy, sx = divmod(int(np.argmax(vals)), w_ds)
                        if float(vals[sy, sx]) <= min_pick_geo_c:
                            break
                        if not _try_add_pad(sy, sx):
                            occ[sy, sx] = True

                    if cand_pads:
                        # Never raise eff_hm/eff_em above earlier accepted placements (prevents false bleed demotion on sp_n>1!)
                        if p_strips or p_pads:
                            eff_hm = min(eff_hm, cand_hm)
                            eff_em = min(eff_em, cand_em)
                        else:
                            eff_hm, eff_em = cand_hm, cand_em
                        p_pads = list(p_pads) + cand_pads
                        pad_u8 = cand_pad_only_u8
                        placed_u8 = cand_all_u8
                        rem_pads -= len(cand_pads)
                        base_strip_ds = cv2.resize(placed_u8.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.25
                        ys_bs, xs_bs = np.where(base_strip_ds)
                        base_seeds_c = list(zip(ys_bs.tolist(), xs_bs.tolist()))
                        cur_m_c = placed_u8.astype(bool)
                        _, cur_unr_c, cur_geo_c, cur_pok_c = _eval_coverage(p_strips, cur_m_c, base_seeds_c, 0, 0)
                        anti_spin_ok = (len(p_strips) > 0) or (len(p_pads) >= 2) or (piece_span_mm < 18.0)
                        if cur_unr_c <= 0.08 and (cur_geo_c <= cantilever_limit or cur_pok_c) and anti_spin_ok:
                            break

            p_strip_mask = strip_u8.astype(bool)
            p_dots: list[tuple[int, int]] = []
            p_dot_mask = pad_u8.astype(bool)
            p_foam_mask = p_strip_mask | p_dot_mask
            p_seeds = _seeds_from_mask(p_foam_mask)
            p_support_z = float(np.median(z_surface[p_foam_mask])) if p_foam_mask.any() else support_z_target
            if cand_mode == "stepped_rabbet":
                p_support_z = z_peak
                non_coplanar_px = 0
                if p_foam_mask.any():
                    non_coplanar_px += int((p_foam_mask & (~solid_support)).sum())
                    for st_chk in p_strips + p_pads:
                        chk_u8, _, _ = _strip_rect_mask_and_corners(
                            H, W, st_chk["p1"], st_chk["p2"],
                            float(st_chk.get("width_mm", eff_sw)),
                            float(st_chk.get("len_mm", eff_sw)),
                            float(ppm),
                        )
                        chk_b = chk_u8.astype(bool)
                        if chk_b.any():
                            zv_c = z_surface[chk_b]
                            max_strip_z_tol = (0.75 + COPLANAR_TOL_MM + 1e-5) if canon_style == "contour_relief" else (2.0 * COPLANAR_TOL_MM + 1e-5)
                            if float(zv_c.max() - zv_c.min()) > max_strip_z_tol:
                                non_coplanar_px += int(chk_b.sum())
            elif cand_mode == "zone_relief_040":
                p_support_z = z_peak
                non_coplanar_px = (
                    int((p_foam_mask & ((~solid_support) | (z_surface < z_peak - 0.40 - COPLANAR_TOL_MM) | (z_surface > z_peak + COPLANAR_TOL_MM))).sum())
                    if p_foam_mask.any()
                    else 0
                )
            elif cand_mode == "zone_relief_075":
                p_support_z = z_peak
                non_coplanar_px = (
                    int((p_foam_mask & ((~solid_support) | (z_surface < z_peak - 0.75 - COPLANAR_TOL_MM) | (z_surface > z_peak + COPLANAR_TOL_MM))).sum())
                    if p_foam_mask.any()
                    else 0
                )
            else:
                non_coplanar_px = (
                    int((p_foam_mask & ((~solid_support) | (np.abs(z_surface - p_support_z) > COPLANAR_TOL_MM))).sum())
                    if p_foam_mask.any()
                    else 0
                )
            bad_air_mask = (~ov) if opaque_border_b is None else ((~ov) | (~opaque_border_b))
            p_air = (int((p_foam_mask & bad_air_mask).sum()) + non_coplanar_px) if p_foam_mask.any() else 0
            p_bleed = int((p_foam_mask & (strip_edt_mm < eff_hm - 1e-6)).sum()) if p_foam_mask.any() else 0
            p_exp_viol = 0
            p_min_exp: float | None = (
                float(edt_exposed_mm[p_foam_mask].min()) if p_foam_mask.any() else None
            )
            p_min_pad: float = 0.0
            for st in p_strips + p_pads:
                sw_st = float(st.get("width_mm", eff_sw))
                sl_st = float(st.get("len_mm", sw_st))
                dim_st = min(sw_st, sl_st)
                p_min_pad = dim_st if p_min_pad <= 0.0 else min(p_min_pad, dim_st)
                st_u8, st_corners, st_oob = _strip_rect_mask_and_corners(
                    H, W, st["p1"], st["p2"], sw_st, sl_st, float(ppm),
                )
                if st_oob:
                    p_air += 1
                st_exp_bad = bool((st_u8.astype(bool) & (edt_exposed_mm < base_exposed_margin - 1e-6)).any())
                for kx, ky in st_corners:
                    if _bilinear_sample(strip_edt_mm, kx, ky) < eff_hm - 1e-6:
                        p_bleed += 1
                    c_exp = _bilinear_sample(edt_exposed_mm, kx, ky)
                    if p_min_exp is None or c_exp < p_min_exp:
                        p_min_exp = c_exp
                    if c_exp < base_exposed_margin - 1e-6:
                        st_exp_bad = True
                if st_exp_bad:
                    p_exp_viol += 1
            if p_min_exp is not None and p_min_exp >= 900.0:
                p_min_exp = None
            if p_foam_mask.any() and (z_peak - p_support_z) > COPLANAR_TOL_MM:
                new_sp = max(1, int(math.ceil((z_peak + foam_step_mm - p_support_z - 1e-6) / foam_step_mm)))
            else:
                new_sp = 1
            return (
                p_strips, p_pads, p_dots, p_strip_mask, p_dot_mask, p_foam_mask,
                p_seeds, eff_sw, p_support_z, p_air, p_bleed, new_sp,
                p_min_pad, p_min_exp, p_exp_viol,
            )

        # Try candidate coplanar plateaus (highest solid plateau first for centered heroes, then largest area fallback)
        # and converge spacer_layers against actual post-placement support_z (prevents post-hoc 2->3 escalation!).
        chosen_valid = False
        for cand_idx, (cand_ov_p, cand_sz_p, cand_mode_p) in enumerate(plateau_cands):
            if cand_idx > 0:
                ov = cand_ov_p
                support_z_target = cand_sz_p
                cand_mode = cand_mode_p
                edt_ov_mm = np.maximum(
                    0.0,
                    _fast_edt(np.pad(ov, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
                ) / float(ppm)
                spacer_layers = (
                    max(1, int(math.ceil((z_peak + foam_step_mm - support_z_target - 1e-6) / foam_step_mm)))
                    if (ov.any() and (z_peak - support_z_target) > COPLANAR_TOL_MM)
                    else 1
                )
            for _sp_pass in range(3):
                (
                    strips, pads, dots, strip_mask, dot_mask, foam_mask,
                    seeds, eff_strip_w_mm, support_z, air_px, bleed_px, new_spacer_layers,
                    min_pad_mm, min_exp_mm, exp_viol,
                ) = _place_for_spacer(spacer_layers)
                if new_spacer_layers > spacer_layers and _sp_pass < 2:
                    spacer_layers = new_spacer_layers
                    continue
                spacer_layers = new_spacer_layers
                break

            _, unreach_frac, max_geo, perimeter_bridged_ok = _eval_coverage(
                strips, foam_mask, seeds, air_px, bleed_px
            )
            cand_ok = not (
                (not foam_mask.any())
                or air_px > 0
                or bleed_px > 0
                or exp_viol > 0
                or (min_pad_mm > 0.0 and min_pad_mm < 2.5 - 1e-6)
                or (spacer_layers > 2 and len(dots) > 0)
                or unreach_frac > 0.08
                or (not perimeter_bridged_ok and max_geo > cantilever_limit)
            )
            if cand_ok:
                chosen_valid = True
                break

        if not chosen_valid:
            eff_bondings[i] = "FLAT_GLUE"
            _record_flat_glue(i, m_i, "FLAT_GLUE")
            continue

        # Advance physical Z surface & ceiling height:
        # Promote ONLY the coplanar resting plateau (m_i & ov) and mark cantilevered hollow overhangs (m_i & ~ov)
        # non-load-bearing (solid_support=False) so subsequent layers never mount foam strips/pads over hollow cavities!
        if cand_mode != "coplanar":
            cand_hosts = np.unique(top_layer_id[foam_mask if (top_layer_id[foam_mask] >= 0).any() else ov])
            cand_hosts = [int(h) for h in cand_hosts if 0 <= int(h) < i]
            host_id = max(cand_hosts, key=lambda h: (round(float(z_cum[h]), 3), h)) if cand_hosts else _dominant_host_layer(top_layer_id, foam_mask, fallback=max(0, i - 1))
            hz_eff = float(z_cum[host_id]) if 0 <= int(host_id) < len(z_cum) else support_z
            if (z_peak - hz_eff) > COPLANAR_TOL_MM:
                spacer_layers = max(spacer_layers, int(math.ceil((z_peak + foam_step_mm - hz_eff - 1e-6) / foam_step_mm)))
            layer_top_z = max(support_z, hz_eff) + foam_step_mm * spacer_layers + sheet_thick_mm[i]
        else:
            host_id = _dominant_host_layer(top_layer_id, foam_mask, fallback=max(0, i - 1))
            layer_top_z = support_z + foam_step_mm * spacer_layers + sheet_thick_mm[i]
        supported_i = m_i & ov
        hover_i = m_i & (~supported_i)
        if canon_style == "contour_relief" and supported_i.any() and hover_i.any():
            edt_sup_mm = _fast_edt(~supported_i) / float(ppm)
            bridged_i = hover_i & below_union & (edt_sup_mm <= 4.5)
            effective_sup_i = supported_i | bridged_i
            true_hover_i = m_i & (~effective_sup_i)
        else:
            effective_sup_i = supported_i
            true_hover_i = hover_i
        z_surface = np.where(effective_sup_i, np.maximum(z_surface, layer_top_z), z_surface)
        z_ceiling = np.where(m_i, np.maximum(z_ceiling, layer_top_z), z_ceiling)
        zone_floor_i = round(float(layer_top_z - sheet_thick_mm[i]), 3)
        z_foam_floor = np.where(m_i, np.maximum(z_foam_floor, zone_floor_i), z_foam_floor)
        top_layer_id = np.where(effective_sup_i, i, top_layer_id)
        ceiling_layer_id = np.where(m_i, i, ceiling_layer_id)
        solid_support |= effective_sup_i
        if true_hover_i.any():
            solid_support[true_hover_i] = False
        below_union |= m_i

        fp_pcs = len(strips) + len(pads) + len(dots)
        tot_pcs = fp_pcs * max(1, int(spacer_layers))
        pad_d_val = (
            round(min(min(float(pd.get("width_mm", 4.0)), float(pd.get("len_mm", 4.0))) for pd in pads), 1)
            if pads
            else 0.0
        )
        dt_i_max_mm = 2.0 * float(cv2.distanceTransform(m_i.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6) if m_i.any() else 0.0
        pads_valid_cfh = (len(pads) == 0) or (pad_d_val >= 3.5 - 1e-6)
        strips_valid_cfh = (len(strips) == 0) or (
            min(
                min(float(st.get("width_mm", eff_strip_w_mm)), float(st.get("len_mm", eff_strip_w_mm)))
                for st in strips
            )
            >= 2.5 - 1e-6
        )
        has_centered_foam = bool(
            (len(pads) >= 1 or any(str(st.get("side", "")) == "Center" for st in strips))
            and pads_valid_cfh
            and strips_valid_cfh
        )
        is_centered_foam_hero = bool(
            (not is_framed_i)
            and (not perimeter_only)
            and area_mm2_i >= 120.0
            and dt_i_max_mm >= 6.0 - 1e-6
            and len(dots) == 0
            and has_centered_foam
        )
        placements.append({
            "layer_idx": i, "bonding": "FOAM_TAPE", "strips": strips, "pads": pads, "dots": dots,
            "strip_mask": strip_mask, "dot_mask": dot_mask,
            "foam_over_air_px": air_px, "edge_bleed_px": bleed_px,
            "max_geo_mm": round(max_geo, 1),
            "footprint_pieces": fp_pcs,
            "total_pieces": tot_pcs,
            "spacer_layers": int(spacer_layers),
            "stack_height_mm": round(float(z_ceiling.max()), 2),
            "mount_host_layer": host_id,
            "strip_w_mm": round(eff_strip_w_mm, 1) if strips else 0.0,
            "pad_d_mm": pad_d_val,
            "dot_d_mm": 0.0,
            "min_pad_mm": round(min_pad_mm, 2),
            "min_exposed_setback_mm": round(min_exp_mm, 2) if min_exp_mm is not None else None,
            "exposed_edge_violations": int(exp_viol),
            "req_exposed_margin_mm": round(base_exposed_margin, 2),
            "is_centered_foam_hero": is_centered_foam_hero,
            **_hybrid_fields(i, "FOAM_TAPE", spacer_layers),
        })
        z_cum.append(_layer_z_from_host(host_id, "FOAM_TAPE", spacer_layers, i))

    # Bounded 1-pass physical cliff resolution: if a single-piece auto-demoted narrow accent
    # rests predominantly (>=50%) on a 1x FOAM_TAPE host H and extends cleanly onto H's direct
    # solid parent P (100% backed by H|P, with H 100% backed by P), demoting H to FLAT_GLUE on P
    # removes the 1.05mm foam step (reducing it to a smooth 0.25mm cardstock step) cleanly!
    if _allow_cliff_demote:
        demote_hosts: set[int] = set()
        for idx_c in range(1, len(placements)):
            pl_c = placements[idx_c]
            if (
                bondings[idx_c] == "FOAM_TAPE"
                and eff_bondings[idx_c] == "FLAT_GLUE"
                and int(pl_c.get("foam_over_air_px", 0)) > 0
            ):
                h_idx = pl_c.get("mount_host_layer")
                if h_idx is None or not (0 < int(h_idx) < idx_c):
                    continue
                h_idx = int(h_idx)
                pl_h = placements[h_idx]
                if pl_h.get("bonding") != "FOAM_TAPE" or int(pl_h.get("spacer_layers", 0)) != 1:
                    continue
                p_idx = pl_h.get("mount_host_layer")
                if p_idx is None or not (0 <= int(p_idx) < h_idx):
                    continue
                p_idx = int(p_idx)
                m_c = masks_b2f[idx_c].astype(bool)
                m_h = masks_b2f[h_idx].astype(bool)
                m_p = masks_b2f[p_idx].astype(bool)
                n_cc_c = int(cv2.connectedComponentsWithStats(m_c.astype(np.uint8), connectivity=8)[0] - 1)
                if n_cc_c != 1 or not m_c.any():
                    continue
                on_h_frac = float((m_c & m_h).sum()) / float(m_c.sum())
                if on_h_frac >= 0.50 and (not (m_c & ~(m_h | m_p)).any()) and (not (m_h & ~m_p).any()):
                    demote_hosts.add(h_idx)
        if demote_hosts:
            adj_bondings = list(bondings)
            adj_sub_stack = list(sub_stack_bondings) if sub_stack_bondings is not None else None
            for h_idx in demote_hosts:
                adj_bondings[h_idx] = "FLAT_GLUE"
                if adj_sub_stack is not None and h_idx < len(adj_sub_stack):
                    adj_sub_stack[h_idx] = "ADHESIVE_SHEET" if canon_style == "contour_relief" else "FLAT_GLUE"
            retry_pls, retry_bds = compute_human_foam_placements(
                masks_b2f,
                adj_bondings,
                ppm,
                dot_d_mm=dot_d_mm,
                strip_w_mm=strip_w_mm,
                margin_mm=margin_mm,
                max_cantilever_mm=max_cantilever_mm,
                max_dots=max_dots,
                perimeter_only=perimeter_only,
                opaque_border_mask=opaque_border_mask,
                _allow_cliff_demote=False,
                multipiece_layer_indices=multipiece_layer_indices,
                sub_stack_bondings=adj_sub_stack,
                depth_zone_ids=depth_zone_ids,
                zone_foam_mm=zone_foam_mm,
                layer_thicknesses_mm=layer_thicknesses_mm,
                style_profile=style_profile,
            )
            orig_air = sum(int(p.get("foam_over_air_px", 0)) for p in placements)
            retry_air = sum(int(p.get("foam_over_air_px", 0)) for p in retry_pls)
            retry_bleed = sum(int(p.get("edge_bleed_px", 0)) for p in retry_pls)
            retry_exp = sum(int(p.get("exposed_edge_violations", 0)) for p in retry_pls)
            if retry_air < orig_air and retry_bleed == 0 and retry_exp == 0:
                placements, eff_bondings = retry_pls, retry_bds

    # Enforce MAX_STACK_HEIGHT_MM (9.0 mm) rabbet-depth ceiling on framed contour_relief stacks:
    if _allow_cliff_demote and stack_has_frame and canon_style == "contour_relief" and n_layers > 1:
        def _calc_hybrid_z_total(pls_chk: list[dict]) -> tuple[float, float, int]:
            fixed_mm = 0.0
            foam_mm_tot = 0.0
            foam_units = 0
            for idx_z, pl_z in enumerate(pls_chk):
                t_p = float(pl_z.get("layer_thickness_mm") or DEFAULT_FLUSH_SHEET_THICKNESS_MM)
                fixed_mm += t_p
                if idx_z == 0:
                    continue
                ssb_z = str(pl_z.get("sub_stack_bonding") or "").strip().upper()
                if ssb_z == "ADHESIVE_SHEET":
                    fixed_mm += float(DEFAULT_ADHESIVE_SHEET_THICKNESS_MM)
                elif str(pl_z.get("bonding") or "").strip().upper() == "FOAM_TAPE":
                    sp_u = max(1, int(pl_z.get("spacer_layers", 1) or 1))
                    zf_u = float(pl_z.get("zone_foam_mm") or foam_step_mm)
                    foam_units += sp_u
                    foam_mm_tot += sp_u * zf_u
            return fixed_mm + foam_mm_tot, fixed_mm, foam_units

        tot_z_mm, fixed_z_mm, total_sp_units = _calc_hybrid_z_total(placements)
        if tot_z_mm > float(MAX_STACK_HEIGHT_MM) - 0.02 and total_sp_units > 0:
            avail_foam_mm = max(0.0, float(MAX_STACK_HEIGHT_MM) - 0.08 - fixed_z_mm)
            clamped_zf = math.floor((avail_foam_mm / float(total_sp_units)) * 100.0) / 100.0
            adj_b_z = list(eff_bondings)
            adj_ss_z = [
                ("BASE" if idx_z == 0 else str(placements[idx_z].get("sub_stack_bonding") or ("FOAM_SPACER" if eff_bondings[idx_z] == "FOAM_TAPE" else "ADHESIVE_SHEET")))
                for idx_z in range(n_layers)
            ]
            if clamped_zf < 0.40:
                clamped_zf = 0.40
                max_units = max(1, int(math.floor((float(MAX_STACK_HEIGHT_MM) - 0.08 - fixed_z_mm) / 0.40)))
                foam_idxs = [
                    idx_z for idx_z in range(1, n_layers)
                    if str(placements[idx_z].get("bonding") or "").upper() == "FOAM_TAPE"
                ]
                # Preserve the outermost framed spacer last; demote earliest excess interior spacers to ADHESIVE_SHEET
                for dem_idx in foam_idxs[:-1]:
                    if len([k for k in foam_idxs if adj_b_z[k] == "FOAM_TAPE"]) <= max_units:
                        break
                    adj_b_z[dem_idx] = "FLAT_GLUE"
                    adj_ss_z[dem_idx] = "ADHESIVE_SHEET"
            placements, eff_bondings = compute_human_foam_placements(
                masks_b2f,
                adj_b_z,
                ppm,
                dot_d_mm=dot_d_mm,
                strip_w_mm=strip_w_mm,
                margin_mm=margin_mm,
                max_cantilever_mm=max_cantilever_mm,
                max_dots=max_dots,
                perimeter_only=perimeter_only,
                opaque_border_mask=opaque_border_mask,
                _allow_cliff_demote=False,
                multipiece_layer_indices=multipiece_layer_indices,
                sub_stack_bondings=adj_ss_z,
                depth_zone_ids=depth_zone_ids,
                zone_foam_mm=max(0.40, clamped_zf),
                layer_thicknesses_mm=layer_thicknesses_mm,
                style_profile=style_profile,
            )

    return placements, eff_bondings


def _load_ui_font(size: int):
    for fp in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.isfile(fp):
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _text_width_px(draw: ImageDraw.ImageDraw, text: str, font) -> float:
    """Measure exact rendered pixel width of text including glyph bounding-box overhang."""
    if not text:
        return 0.0
    bbox = draw.textbbox((0, 0), text, font=font)
    return max(float(draw.textlength(text, font=font)), float(bbox[2] - min(0, bbox[0])))


def _wrap_text_lines(draw: ImageDraw.ImageDraw, text: str, font, max_w: float, indent: str = "") -> list[str]:
    """Word-wrap text strictly inside max_w pixels, falling back to character wrapping for overlong tokens."""
    if _text_width_px(draw, text, font) <= max_w:
        return [text]
    words = text.split(" ")
    lines: list[str] = []
    cur = ""
    for word in words:
        cand = word if not cur else f"{cur} {word}"
        if _text_width_px(draw, cand, font) <= max_w:
            cur = cand
            continue
        if cur:
            lines.append(cur)
            cur = ""
        pref = indent if lines else ""
        if _text_width_px(draw, pref + word, font) <= max_w:
            cur = pref + word
        else:
            chunk = pref
            for ch in word:
                if _text_width_px(draw, chunk + ch, font) <= max_w or not chunk:
                    chunk += ch
                else:
                    lines.append(chunk)
                    chunk = indent + ch
            cur = chunk
    if cur:
        lines.append(cur)
    return lines or [text]


def _wrap_strip_caption(
    draw: ImageDraw.ImageDraw,
    items: list[str],
    font,
    max_w: float,
    prefix: str = "Strips: ",
) -> list[str]:
    """Wrap '<prefix>a, b, c...' strictly inside max_w pixels at comma-item boundaries without breaking dimensions."""
    if not items:
        return []
    full = prefix + ", ".join(items)
    if _text_width_px(draw, full, font) <= max_w:
        return [full]
    lines: list[str] = []
    cur = prefix
    first_on_line = True
    for idx, item in enumerate(items):
        has_more = idx < len(items) - 1
        sep = "" if first_on_line else ", "
        suffix = "," if has_more else ""
        cand = cur + sep + item + suffix
        if _text_width_px(draw, cand, font) <= max_w or first_on_line:
            cur = cur + sep + item
            first_on_line = False
        else:
            lines.append(cur + ",")
            cur = "  " + item
            first_on_line = False
    if cur:
        lines.append(cur)
    safe_lines: list[str] = []
    for ln in lines:
        safe_lines.extend(_wrap_text_lines(draw, ln, font, max_w, indent="  "))
    return safe_lines


def render_blueprint_v2(
    item_id,
    masks_b2f,
    bondings,
    placements,
    swatches,
    r25_img,
    mfg_info,
    out_png,
    ppm=5.0,
    multipiece_layers=None,
    layer_metadata=None,
    support_layer_indices=None,
):
    """Render printable Blueprint v2 with exact-ppm scaled strips/dots, mirrored orientation, and mount targets."""
    n = len(masks_b2f)
    meta_list = list(layer_metadata or [])
    child_to_parent: dict[int, int] = {}
    for idx_m in range(n):
        if idx_m < len(meta_list):
            md = meta_list[idx_m]
            sup_v = md.get("support_layer_idx") if isinstance(md, dict) else getattr(md, "support_layer_idx", None)
            if sup_v is None:
                sup_v = md.get("parent_z_idx") if isinstance(md, dict) else getattr(md, "parent_z_idx", None)
            if sup_v is not None and not isinstance(sup_v, bool):
                try:
                    pi = int(sup_v)
                    if 0 <= pi < idx_m:
                        child_to_parent[idx_m] = pi
                except (TypeError, ValueError):
                    pass
    if isinstance(support_layer_indices, dict):
        for ch_k, p_v in support_layer_indices.items():
            try:
                ci, pi = int(ch_k), int(p_v)
                if 0 <= pi < ci < n:
                    child_to_parent[ci] = pi
            except (TypeError, ValueError):
                pass
    elif isinstance(support_layer_indices, (list, tuple)):
        for ci, p_v in enumerate(support_layer_indices):
            if p_v is not None and not isinstance(p_v, bool):
                try:
                    pi = int(p_v)
                    if 0 <= pi < ci < n:
                        child_to_parent[ci] = pi
                except (TypeError, ValueError):
                    pass
    parent_to_children: dict[int, list[int]] = {}
    for ci, pi in sorted(child_to_parent.items()):
        parent_to_children.setdefault(pi, []).append(ci)
    amodal_parent_set: set[int] = set()
    for idx_m in range(n):
        md = meta_list[idx_m] if idx_m < len(meta_list) else {}
        is_am = bool(md.get("amodal_completed") if isinstance(md, dict) else getattr(md, "amodal_completed", False))
        sm = str((md.get("support_mode") if isinstance(md, dict) else getattr(md, "support_mode", "")) or "").strip().lower()
        if is_am or sm in ("amodal_base", "occluded_subpart"):
            amodal_parent_set.add(idx_m)
    mp_by_idx: dict[int, int] = {}
    for entry in (multipiece_layers or []):
        if isinstance(entry, dict) and entry.get("layer_idx") is not None:
            lidx = int(entry["layer_idx"])
            pc = int(entry.get("piece_count", 0))
            if pc > 1:
                mp_by_idx[lidx] = pc
    for idx_p, pl_p in enumerate(placements or []):
        if isinstance(pl_p, dict) and pl_p.get("is_multipiece_applique"):
            pc = int(pl_p.get("applique_piece_count", 0))
            if pc > 1:
                mp_by_idx[idx_p] = max(mp_by_idx.get(idx_p, 0), pc)
    cols = 4
    rows = int(np.ceil(n / cols))
    H_full, W_full = masks_b2f[0].shape
    ppm_eff = max(0.5, float(ppm))
    tw, th = 360, int(round(360 * H_full / W_full))
    W = cols * (tw + 16) + 24
    hdr_h = 352
    text_pad_x = 4
    max_text_w = float(tw - 16)
    line_h = 19

    f_title = _load_ui_font(22)
    f_sub = _load_ui_font(15)
    f_tile = _load_ui_font(13)

    measure_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    tile_captions: list[list[tuple[str, tuple[int, int, int]]]] = []
    has_hybrid_bp = False
    has_adhesive_sheet_bp = False
    for i in range(n):
        p = placements[i]
        sw_i = swatches[i] if i < len(swatches) else {}
        sub_stack = str(sw_i.get("sub_stack_bonding") or p.get("sub_stack_bonding") or "").strip().upper()
        if sub_stack == "ADHESIVE_SHEET":
            has_adhesive_sheet_bp = True
            has_hybrid_bp = True
        if p.get("zone_foam_mm") is not None and abs(float(p["zone_foam_mm"]) - 0.80) > 0.05:
            has_hybrid_bp = True
        dz_i = sw_i.get("depth_zone_id") if sw_i.get("depth_zone_id") is not None else p.get("depth_zone_id")
        dz_txt = f" [Z{dz_i}]" if dz_i is not None else ""
        zone_mm = float(p.get("zone_foam_mm") or 0.80)
        sp_n = int(p.get("spacer_layers", 1 if bondings[i] == "FOAM_TAPE" else 0))
        host = p.get("mount_host_layer")
        host_txt = f" -> on L{int(host):02d}" if host is not None else ""
        if i == 0:
            badge = "BASE"
            badge_col = (60, 70, 82)
        elif bondings[i] == "FOAM_TAPE":
            badge = f"{sp_n}x{zone_mm:.1f}mm FOAM TAPE" if (sp_n > 1 or abs(zone_mm - 0.80) > 0.05) else "FOAM TAPE"
            badge_col = (0, 105, 120)
        elif i in mp_by_idx:
            if sub_stack == "ADHESIVE_SHEET":
                badge = f"ADHESIVE SHEET • FLUSH • {mp_by_idx[i]} PIECES"
                badge_col = (115, 55, 140)
            else:
                badge = f"FLAT GLUE • {mp_by_idx[i]} PIECES (NO FOAM TAPE)"
                badge_col = (185, 70, 15)
        elif sub_stack == "ADHESIVE_SHEET":
            badge = "ADHESIVE SHEET • FLUSH"
            badge_col = (115, 55, 140)
        else:
            badge = "FLAT GLUE"
            badge_col = (150, 75, 25)
        cap_lines: list[tuple[str, tuple[int, int, int]]] = []
        title_str = f"L{i:02d}: {sw_i['swatch_name']} [{badge}]{dz_txt}{host_txt}"
        for ln in _wrap_text_lines(measure_draw, title_str, f_tile, max_text_w, indent="  "):
            cap_lines.append((ln, (30, 35, 45)))
        st_raw_bp = p.get("strips", [])
        long_strips_bp = [st for st in st_raw_bp if st.get("side") != "Pad"]
        pads_all_bp = list(p.get("pads", [])) + [st for st in st_raw_bp if st.get("side") == "Pad"]
        if i == 0:
            pcs_txt = "Base backer sheet (0 foam pads)"
        elif i in mp_by_idx:
            if sub_stack == "ADHESIVE_SHEET":
                pcs_txt = f"Adhesive sheet appliqué: press {mp_by_idx[i]} pieces flush{host_txt} (0.05mm) | air={p['foam_over_air_px']}"
            else:
                pcs_txt = f"Multi-piece appliqué: glue {mp_by_idx[i]} pieces flush{host_txt} (NO FOAM TAPE) | air={p['foam_over_air_px']}"
        elif bondings[i] != "FOAM_TAPE":
            if sub_stack == "ADHESIVE_SHEET":
                pcs_txt = f"Adhesive sheet flush{host_txt} (0 foam pads) | air={p['foam_over_air_px']}"
            else:
                pcs_txt = f"Glue flush{host_txt} (0 foam pads) | air={p['foam_over_air_px']}"
        else:
            n_long = len(long_strips_bp)
            n_pads = len(pads_all_bp) + len(p.get("dots", []))
            s_lbl = "strip" if n_long == 1 else "strips"
            p_lbl = "pad" if n_pads == 1 else "pads"
            if n_long > 0 and n_pads > 0:
                part_desc = f"{n_long} {s_lbl} + {n_pads} {p_lbl}"
            elif n_pads > 0:
                part_desc = f"{n_pads} foam {p_lbl}"
            else:
                part_desc = f"{n_long} {s_lbl}"
            tot_p = int(p.get("total_pieces", 0))
            pc_lbl = "pc" if tot_p == 1 else "pcs"
            if sp_n > 1 and p.get("footprint_pieces", 0) > 0:
                pcs_txt = f"{part_desc} x{sp_n} = {tot_p} {pc_lbl} | air={p['foam_over_air_px']}"
            else:
                pcs_txt = f"{part_desc} ({tot_p} {pc_lbl}) | air={p['foam_over_air_px']}"
        for ln in _wrap_text_lines(measure_draw, pcs_txt, f_tile, max_text_w, indent="  "):
            cap_lines.append((ln, badge_col))
        if long_strips_bp:
            dim_counts: dict[str, int] = {}
            for st in long_strips_bp:
                lbl = f"{float(st.get('width_mm', 3.0)):.1f}x{_fmt_strip_mm(st['len_mm'])}mm"
                dim_counts[lbl] = dim_counts.get(lbl, 0) + 1
            strip_items = [f"{cnt}x({lbl})" if cnt > 1 else lbl for lbl, cnt in dim_counts.items()]
            for ln in _wrap_strip_caption(measure_draw, strip_items, f_tile, max_text_w, prefix="Strips: "):
                cap_lines.append((ln, (95, 70, 45)))
        if pads_all_bp:
            pad_counts: dict[str, int] = {}
            for pd in pads_all_bp:
                pw = float(pd.get("width_mm", pd.get("w_mm", 4.0)))
                pl_mm = float(pd.get("len_mm", pd.get("h_mm", pw)))
                lbl = f"{pw:.1f}x{pl_mm:.1f}mm"
                pad_counts[lbl] = pad_counts.get(lbl, 0) + 1
            pad_items = [f"{cnt}x {lbl}" if cnt > 1 else lbl for lbl, cnt in pad_counts.items()]
            for ln in _wrap_strip_caption(measure_draw, pad_items, f_tile, max_text_w, prefix="Pads: "):
                cap_lines.append((ln, (95, 70, 45)))
        children_i = parent_to_children.get(i, [])
        if children_i and (i in amodal_parent_set):
            child_tags = ", ".join(f"L{ci:02d}" for ci in children_i)
            sup_str = f"Supports {child_tags} [Amodal Base]"
            for ln in _wrap_text_lines(measure_draw, sup_str, f_tile, max_text_w, indent="  "):
                cap_lines.append((ln, (16, 95, 118)))
        if i in child_to_parent:
            p_i = child_to_parent[i]
            md_i = meta_list[i] if i < len(meta_list) else {}
            md_p = meta_list[p_i] if p_i < len(meta_list) else {}
            sm_i = str((md_i.get("support_mode") if isinstance(md_i, dict) else getattr(md_i, "support_mode", "")) or "").strip().lower()
            sm_p = str((md_p.get("support_mode") if isinstance(md_p, dict) else getattr(md_p, "support_mode", "")) or "").strip().lower()
            role_raw = (
                (md_i.get("part_role") if isinstance(md_i, dict) else getattr(md_i, "part_role", None))
                or sw_i.get("swatch_name")
                or f"part_{i}"
            )
            if sm_i == "enclosing_frame" or sm_p == "enclosing_frame":
                align_str = f"Align onto L{p_i:02d}"
            else:
                align_str = f"Align onto L{p_i:02d} ({role_raw})"
            for ln in _wrap_text_lines(measure_draw, align_str, f_tile, max_text_w, indent="  "):
                cap_lines.append((ln, (125, 65, 20)))
        tile_captions.append(cap_lines)

    row_y0s: list[int] = []
    cur_y = hdr_h
    for r in range(rows):
        row_caps = tile_captions[r * cols:min(n, (r + 1) * cols)]
        max_lines_r = max((len(c_lns) for c_lns in row_caps), default=3)
        cell_h_r = th + max(76, 5 + max_lines_r * line_h + 14)
        row_y0s.append(cur_y)
        cur_y += cell_h_r + 12

    canvas = Image.new("RGB", (W, cur_y + 24), (246, 245, 242))
    d = ImageDraw.Draw(canvas)

    prev_im = Image.fromarray(r25_img)
    prev_im.thumbnail((270, 270))
    canvas.paste(prev_im, (18, 22))
    d.text((310, 14), f"HUMAN-PLACEABLE FOAM BLUEPRINT v2: {item_id}", fill=(25, 30, 38), font=f_title)
    cum_h = max((float(p.get("stack_height_mm", 0.0)) for p in placements), default=0.25)
    if cum_h <= 0.25:
        cum_h = 0.25 + sum(1.05 if b == "FOAM_TAPE" else 0.25 for b in bondings[1:])
    if has_hybrid_bp and cum_h <= MAX_STACK_HEIGHT_MM:
        h_note = f"(<= {MAX_STACK_HEIGHT_MM:.1f}mm hybrid)"
    else:
        h_note = "(<=18mm)" if cum_h <= 18.0 else "(>18mm deep-frame)"
    tot_pcs = sum(int(p.get("total_pieces", 0)) for p in placements)
    d.text(
        (310, 44),
        f"Layers: {n}  |  Max Stack Height: {cum_h:.2f} mm {h_note}  |  Foam Pieces (incl. stacked): {tot_pcs}  |  Joy Xtra Cut: {mfg_info.get('est_cut_min', 0):.1f} min",
        fill=(70, 80, 95), font=f_sub,
    )
    d.text((310, 72), "CARDSTOCK SHOPPING LIST (Unique Swatch + Hex):", fill=(30, 35, 45), font=f_sub)

    seen = {}
    for s in swatches:
        key = (s["swatch_name"], s["swatch_hex"].upper())
        seen[key] = seen.get(key, 0) + 1
    sy, sx = 100, 310
    for (sname, shex), cnt in seen.items():
        hx = shex.lstrip("#")
        rgb = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        d.rectangle([sx, sy, sx + 18, sy + 18], fill=rgb, outline=(80, 80, 80))
        d.text((sx + 24, sy), f"{sname} {shex} ({cnt}x)", fill=(35, 40, 48), font=f_tile)
        sy += 23
        if sy > 280:
            sy = 100
            sx += 310

    d.text(
        (310, 294),
        "BACK-SIDE VIEW (MIRRORED HORIZONTALLY — flip each cutout left-to-right face-down)",
        fill=(155, 40, 30), font=f_sub,
    )
    d.text(
        (310, 318),
        (
            "CYAN = Zone Foam Strips & Pads  |  ADHESIVE SHEET • FLUSH = 0.05mm Sheet  |  FLAT GLUE = Glue Flush  |  0px air/bleed"
            if has_adhesive_sheet_bp
            else "CYAN = Human-Sized Foam Strips & Pads (1/8\" strips & 4mm squares, exact mm below)  |  FLAT GLUE = Glue Flush  |  0px air/bleed"
        ),
        fill=(0, 105, 140), font=f_tile,
    )

    sx_tile = tw / float(max(1, W_full))
    sy_tile = th / float(max(1, H_full))
    px_per_mm_x = ppm_eff * sx_tile
    px_per_mm_y = ppm_eff * sy_tile
    px_per_mm_tile = 0.5 * (px_per_mm_x + px_per_mm_y)

    for i in range(n):
        r, c = divmod(i, cols)
        x0 = 18 + c * (tw + 16)
        y0 = row_y0s[r]
        hx = swatches[i]["swatch_hex"].lstrip("#")
        rgb = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
        lum = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2]
        arr = np.full((H_full, W_full, 3), 42 if lum > 140 else 226, dtype=np.uint8)
        m_back = np.fliplr(masks_b2f[i])
        arr[m_back] = rgb
        tile = Image.fromarray(arr).resize((tw, th), Image.Resampling.LANCZOS)
        td = ImageDraw.Draw(tile)
        p = placements[i]

        # Draw high-contrast crisp scaled filled rectangles for ALL foam strips & square/rect pads AFTER tile resize
        for st in list(p.get("strips", [])) + list(p.get("pads", [])):
            (px1, py1), (px2, py2) = st["p1"], st["p2"]
            dx_f = float(px2 - px1)
            dy_f = float(py2 - py1)
            seg_len_px = math.hypot(dx_f, dy_f)
            w_mm = max(0.5, float(st.get("width_mm", 2.5)))
            l_mm_default = (seg_len_px + 1.0) / ppm_eff
            l_mm = max(w_mm if st.get("side") == "Pad" else 0.5, float(st.get("len_mm", l_mm_default)))
            cx_f = 0.5 * (float(px1) + float(px2))
            cy_f = 0.5 * (float(py1) + float(py2))
            # Mirror horizontally to match np.fliplr back-side orientation
            bx_c = (float(W_full) - 0.5 - cx_f) * sx_tile
            by_c = (cy_f + 0.5) * sy_tile
            if abs(dy_f) <= 1e-6:
                len_tile = max(l_mm * px_per_mm_x, (abs(dx_f) + 1.0) * sx_tile, 3.0)
                wid_tile = max(w_mm * px_per_mm_y, 3.0)
                rx0, rx1 = bx_c - 0.5 * len_tile, bx_c + 0.5 * len_tile
                ry0, ry1 = by_c - 0.5 * wid_tile, by_c + 0.5 * wid_tile
                td.rectangle([rx0 - 1.0, ry0 - 1.0, rx1 + 1.0, ry1 + 1.0], fill=(15, 20, 28))
                td.rectangle([rx0, ry0, rx1, ry1], fill=(0, 230, 255))
            elif abs(dx_f) <= 1e-6:
                wid_tile = max(w_mm * px_per_mm_x, 3.0)
                len_tile = max(l_mm * px_per_mm_y, (abs(dy_f) + 1.0) * sy_tile, 3.0)
                rx0, rx1 = bx_c - 0.5 * wid_tile, bx_c + 0.5 * wid_tile
                ry0, ry1 = by_c - 0.5 * len_tile, by_c + 0.5 * len_tile
                td.rectangle([rx0 - 1.0, ry0 - 1.0, rx1 + 1.0, ry1 + 1.0], fill=(15, 20, 28))
                td.rectangle([rx0, ry0, rx1, ry1], fill=(0, 230, 255))
            else:
                vx, vy = -dx_f * sx_tile, dy_f * sy_tile
                vn = math.hypot(vx, vy)
                ux, uy = vx / vn, vy / vn
                nx_t, ny_t = -uy, ux
                hl_t = 0.5 * max(l_mm * px_per_mm_tile, vn + sx_tile, 3.0)
                hw_t = 0.5 * max(w_mm * px_per_mm_tile, 3.0)
                outer_poly = [
                    (bx_c - (hl_t + 1.0) * ux - (hw_t + 1.0) * nx_t, by_c - (hl_t + 1.0) * uy - (hw_t + 1.0) * ny_t),
                    (bx_c + (hl_t + 1.0) * ux - (hw_t + 1.0) * nx_t, by_c + (hl_t + 1.0) * uy - (hw_t + 1.0) * ny_t),
                    (bx_c + (hl_t + 1.0) * ux + (hw_t + 1.0) * nx_t, by_c + (hl_t + 1.0) * uy + (hw_t + 1.0) * ny_t),
                    (bx_c - (hl_t + 1.0) * ux + (hw_t + 1.0) * nx_t, by_c - (hl_t + 1.0) * uy + (hw_t + 1.0) * ny_t),
                ]
                inner_poly = [
                    (bx_c - hl_t * ux - hw_t * nx_t, by_c - hl_t * uy - hw_t * ny_t),
                    (bx_c + hl_t * ux - hw_t * nx_t, by_c + hl_t * uy - hw_t * ny_t),
                    (bx_c + hl_t * ux + hw_t * nx_t, by_c + hl_t * uy + hw_t * ny_t),
                    (bx_c - hl_t * ux + hw_t * nx_t, by_c - hl_t * uy + hw_t * ny_t),
                ]
                td.polygon(outer_poly, fill=(15, 20, 28))
                td.polygon(inner_poly, fill=(0, 230, 255))

        rd_dot = max(2.0, min(3.2, 0.80 * px_per_mm_tile))
        for (dx, dy) in p.get("dots", []):
            bx = (float(W_full) - 0.5 - float(dx)) * sx_tile
            by = (float(dy) + 0.5) * sy_tile
            td.ellipse([bx - rd_dot - 0.8, by - rd_dot - 0.8, bx + rd_dot + 0.8, by + rd_dot + 0.8], fill=(20, 20, 25))
            td.ellipse([bx - rd_dot - 0.3, by - rd_dot - 0.3, bx + rd_dot + 0.3, by + rd_dot + 0.3], fill=(255, 255, 255))
            td.ellipse([bx - rd_dot + 0.4, by - rd_dot + 0.4, bx + rd_dot - 0.4, by + rd_dot - 0.4], fill=(235, 0, 195))

        if i in amodal_parent_set and parent_to_children.get(i):
            m_parent_back = m_back > 0
            min_cc_px = max(4, int(round(4.0 * ppm_eff * ppm_eff)))
            for ch_idx in parent_to_children[i]:
                m_child_land = np.fliplr((masks_b2f[ch_idx] > 0) & (masks_b2f[i] > 0))
                if not m_child_land.any():
                    m_child_land = np.fliplr(masks_b2f[ch_idx] > 0) & m_parent_back
                if not m_child_land.any():
                    continue
                land_tile = cv2.resize(m_child_land.astype(np.uint8), (tw, th), interpolation=cv2.INTER_NEAREST)
                cnts_t, _ = cv2.findContours(land_tile, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                for cnt_t in cnts_t:
                    if len(cnt_t) < 3:
                        continue
                    pts_t = [(int(pt[0][0]), int(pt[0][1])) for pt in cnt_t]
                    pts_t.append(pts_t[0])
                    td.line(pts_t, fill=(20, 20, 25), width=3)
                    td.line(pts_t, fill=(255, 205, 50), width=1)
                n_cc_c, cc_lbl_c, cc_st_c, cc_cent_c = cv2.connectedComponentsWithStats(
                    m_child_land.astype(np.uint8), connectivity=8
                )
                sig_cids = [
                    cid for cid in range(1, n_cc_c)
                    if int(cc_st_c[cid, cv2.CC_STAT_AREA]) >= min_cc_px
                ]
                if not sig_cids and n_cc_c > 1:
                    sig_cids = [max(range(1, n_cc_c), key=lambda cid: int(cc_st_c[cid, cv2.CC_STAT_AREA]))]
                lbl_ch = f"+L{ch_idx:02d}"
                lb_box = td.textbbox((0, 0), lbl_ch, font=f_tile)
                tw_lbl = max(1, int(lb_box[2] - lb_box[0]))
                th_lbl = max(1, int(lb_box[3] - lb_box[1]))
                for cid in sig_cids:
                    cx_f, cy_f = float(cc_cent_c[cid][0]), float(cc_cent_c[cid][1])
                    ix_f = max(0, min(W_full - 1, int(round(cx_f))))
                    iy_f = max(0, min(H_full - 1, int(round(cy_f))))
                    if int(cc_lbl_c[iy_f, ix_f]) != cid:
                        bx0_f = int(cc_st_c[cid, cv2.CC_STAT_LEFT])
                        by0_f = int(cc_st_c[cid, cv2.CC_STAT_TOP])
                        bw_f = int(cc_st_c[cid, cv2.CC_STAT_WIDTH])
                        bh_f = int(cc_st_c[cid, cv2.CC_STAT_HEIGHT])
                        sub_cc = (cc_lbl_c[by0_f:by0_f + bh_f, bx0_f:bx0_f + bw_f] == cid).astype(np.uint8)
                        dt_cc = cv2.distanceTransform(sub_cc, cv2.DIST_L2, 5)
                        py_pk, px_pk = np.unravel_index(int(np.argmax(dt_cc)), dt_cc.shape)
                        cx_f = float(bx0_f + px_pk)
                        cy_f = float(by0_f + py_pk)
                    cx_t = max(6, min(tw - 7, int(round((cx_f + 0.5) * sx_tile))))
                    cy_t = max(6, min(th - 7, int(round((cy_f + 0.5) * sy_tile))))
                    bx0_t = int(round(float(cc_st_c[cid, cv2.CC_STAT_LEFT]) * sx_tile))
                    by0_t = int(round(float(cc_st_c[cid, cv2.CC_STAT_TOP]) * sy_tile))
                    bx1_t = int(round(float(cc_st_c[cid, cv2.CC_STAT_LEFT] + cc_st_c[cid, cv2.CC_STAT_WIDTH]) * sx_tile))
                    by1_t = int(round(float(cc_st_c[cid, cv2.CC_STAT_TOP] + cc_st_c[cid, cv2.CC_STAT_HEIGHT]) * sy_tile))
                    bw_t = bx1_t - bx0_t
                    bh_t = by1_t - by0_t
                    td.ellipse([cx_t - 5, cy_t - 5, cx_t + 5, cy_t + 5], outline=(20, 20, 25), width=3)
                    td.ellipse([cx_t - 5, cy_t - 5, cx_t + 5, cy_t + 5], outline=(255, 205, 50), width=1)
                    td.line([(cx_t - 7, cy_t), (cx_t + 7, cy_t)], fill=(255, 205, 50), width=1)
                    td.line([(cx_t, cy_t - 7), (cx_t, cy_t + 7)], fill=(255, 205, 50), width=1)
                    if bw_t >= tw_lbl + 18 and bh_t >= th_lbl + 18:
                        if cy_t + 7 + th_lbl <= by1_t - 4:
                            tx = max(2, min(tw - tw_lbl - 2, cx_t - tw_lbl // 2))
                            ty = cy_t + 7
                        else:
                            tx = max(2, min(tw - tw_lbl - 2, cx_t + 7))
                            ty = max(2, min(th - th_lbl - 2, cy_t - th_lbl // 2))
                    else:
                        tx = max(2, min(tw - tw_lbl - 2, cx_t - tw_lbl // 2))
                        ty_below = by1_t + 3
                        ty_above = by0_t - th_lbl - 3
                        ty = ty_below if (ty_below + th_lbl <= th - 2 or ty_above < 2) else ty_above
                        ty = max(2, min(th - th_lbl - 2, ty))
                    td.text((tx + 1, ty + 1), lbl_ch, fill=(20, 20, 25), font=f_tile)
                    td.text((tx, ty), lbl_ch, fill=(255, 220, 80), font=f_tile)

        if i in mp_by_idx:
            pill_txt = f"FLAT GLUE • {mp_by_idx[i]} PIECES (NO FOAM TAPE)"
            td.rectangle([6, 6, tw - 6, 30], fill=(205, 78, 18), outline=(255, 245, 230), width=2)
            td.text((12, 10), pill_txt, fill=(255, 255, 255), font=f_tile)

        canvas.paste(tile, (x0, y0))
        d.rectangle([x0, y0, x0 + tw, y0 + th], outline=(170, 170, 170))
        for k_ln, (txt_ln, col_ln) in enumerate(tile_captions[i]):
            d.text((x0 + text_pad_x, y0 + th + 5 + k_ln * line_h), txt_ln, fill=col_ln, font=f_tile)

    canvas.save(out_png, optimize=True)
    return out_png
