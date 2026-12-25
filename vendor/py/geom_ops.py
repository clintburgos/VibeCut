"""Pure lightweight OpenCV/SciPy geometry primitives shared across vendor domains with zero cross-domain imports."""
from __future__ import annotations

import math

from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import cv2
import numpy as np


def _keep_largest_cc(mask_bool: np.ndarray) -> np.ndarray:
    """Keep only the single largest 8-connected foreground component in a boolean mask."""
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return mask_bool
    best = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    return cc == best


def _smooth_dilate(mask_bool: np.ndarray, radius_px: float) -> np.ndarray:
    """Dilate a silhouette outward and Gaussian-smooth its contour into a clean cuttable halo."""
    if radius_px <= 0:
        return mask_bool.copy()
    r = max(1, int(round(radius_px)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dil = cv2.dilate(mask_bool.astype(np.uint8) * 255, k)
    sig = max(1.0, 0.35 * r)
    ks = int(max(3, 2 * int(round(2.0 * sig)) + 1))
    return cv2.GaussianBlur(dil.astype(np.float32), (ks, ks), sigmaX=sig) >= 127.5


def _geodesic_bfs_dist_mm(mask_bool: np.ndarray, seed_yx: list, ppm: float) -> np.ndarray:
    """Compute exact 8-connected weighted geodesic distance (mm) inside mask_bool via C-speed Dijkstra."""
    H, W = mask_bool.shape
    out = np.full((H, W), np.inf, dtype=np.float32)
    if not seed_yx or not mask_bool.any():
        return out
    ys, xs = np.where(mask_bool)
    n = len(ys)
    idx_map = np.full((H, W), -1, dtype=np.int32)
    idx_map[ys, xs] = np.arange(n, dtype=np.int32)
    src = [int(idx_map[sy, sx]) for sy, sx in seed_yx if 0 <= sy < H and 0 <= sx < W and idx_map[sy, sx] >= 0]
    if not src:
        return out

    rows, cols, data = [], [], []
    for dy, dx, w in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 1.4142135), (1, -1, 1.4142135)):
        y0, y1 = slice(0, H - dy), slice(dy, H)
        if dx == 0:
            x0, x1 = slice(0, W), slice(0, W)
        elif dx > 0:
            x0, x1 = slice(0, W - dx), slice(dx, W)
        else:
            x0, x1 = slice(-dx, W), slice(0, W + dx)
        a = idx_map[y0, x0]
        b = idx_map[y1, x1]
        ok = (a >= 0) & (b >= 0)
        if ok.any():
            u, v = a[ok], b[ok]
            rows.extend([u, v])
            cols.extend([v, u])
            wt = np.full(len(u), w, dtype=np.float32)
            data.extend([wt, wt])
    if rows:
        graph = csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    else:
        graph = csr_matrix((n, n), dtype=np.float32)
    dists = dijkstra(graph, directed=False, indices=np.unique(src), min_only=True)
    out[ys, xs] = dists.astype(np.float32) / float(ppm)
    return out


def kmeans_deterministic(samples: np.ndarray, k: int, seed: int = 42, max_iter: int = 30, eps: float = 0.3) -> np.ndarray:
    """Thread-safe deterministic k-means++ clustering without mutating OpenCV global RNG state."""
    pts = np.asarray(samples, dtype=np.float32)
    n = len(pts)
    if n == 0:
        return np.zeros((0, pts.shape[1] if pts.ndim == 2 else 3), dtype=np.float32)
    k_eff = max(1, min(int(k), n))
    if k_eff == 1:
        return pts.mean(axis=0, keepdims=True).astype(np.float32)

    rng = np.random.default_rng(seed)
    # Deterministic k-means++ center seeding purely in local NumPy RNG
    centers = np.empty((k_eff, pts.shape[1]), dtype=np.float32)
    centers[0] = pts[int(rng.integers(0, n))]
    min_d2 = ((pts - centers[0]) ** 2).sum(axis=1).astype(np.float64)
    for c_i in range(1, k_eff):
        tot = float(min_d2.sum())
        if tot <= 1e-12:
            centers[c_i] = pts[int(rng.integers(0, n))]
        else:
            probs = min_d2 / tot
            idx = int(rng.choice(n, p=probs))
            centers[c_i] = pts[idx]
        d2_new = ((pts - centers[c_i]) ** 2).sum(axis=1).astype(np.float64)
        min_d2 = np.minimum(min_d2, d2_new)

    init_labels = np.argmin(((pts[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), axis=1).astype(np.int32)
    # Ensure every cluster id 0..k_eff-1 has at least 1 assigned point before cv2.kmeans
    uniq = np.unique(init_labels)
    if len(uniq) < k_eff:
        for cid in range(k_eff):
            if cid not in uniq:
                init_labels[cid % n] = cid
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, int(max_iter), float(eps))
    _, _, out_centers = cv2.kmeans(pts, k_eff, init_labels, crit, 1, cv2.KMEANS_USE_INITIAL_LABELS)
    return out_centers.astype(np.float32)


def make_aperture_mask_v2(H, W, pad_px, ppm, shape="arch", expand_mm=0.0,
                          text_boxes=None, text_margin_mm=4.5):
    """Single canonical analytical interior cutout aperture mask (True = hollow window) with text-safe clearance."""
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = 0.5 * W, 0.5 * H
    dx_mm = (xx - cx) / float(ppm)
    dy_mm = (yy - cy) / float(ppm)
    in_w_mm = (W - 2 * pad_px) / float(ppm)
    in_h_mm = (H - 2 * pad_px) / float(ppm)
    margin = 10.0 - expand_mm
    rx = max(12.0, 0.5 * in_w_mm - margin)
    ry = max(12.0, 0.5 * in_h_mm - margin)

    if shape == "oval":
        ap = ((dx_mm / rx) ** 2 + (dy_mm / ry) ** 2) <= 1.0
    elif shape == "scalloped":
        ang = np.arctan2(dy_mm, dx_mm)
        ell_r = np.hypot(dx_mm / max(rx, 1e-3), dy_mm / max(ry, 1e-3))
        wave = 1.0 + (2.6 / max(min(rx, ry), 10.0)) * np.abs(np.sin(12.0 * ang))
        ap = ell_r <= (0.94 * wave)
    elif shape in (None, "", "none"):
        ap = (np.abs(dx_mm) <= max(10.0, 0.5 * in_w_mm - max(0.0, 4.0 - expand_mm))) & (
            np.abs(dy_mm) <= max(10.0, 0.5 * in_h_mm - max(0.0, 4.0 - expand_mm))
        )
    else:
        # Large/square frames (e.g. 8x8 LED lightbox): widen arch with higher spring-line (~0.32 H) so foreground pine
        # trunks & moon halo stay unclipped while preserving sturdy >=7.5 mm rails; compact/portrait frames (5x7, 4x4)
        # keep balanced classical semicircular arch spandrels so corner rosettes & cascading filigree fit cleanly.
        is_large_sq = (min(in_w_mm, in_h_mm) >= 150.0)
        margin_arch = (7.5 if is_large_sq else 9.5) - expand_mm
        rx_a = max(12.0, 0.5 * in_w_mm - margin_arch)
        ry_a = max(12.0, 0.5 * in_h_mm - margin_arch)
        arch_ry = min(rx_a, 0.60 * ry_a) if (is_large_sq or rx_a >= 0.80 * ry_a) else rx_a
        arch_cy = -ry_a + arch_ry
        in_rect = (np.abs(dx_mm) <= rx_a) & (dy_mm >= arch_cy) & (dy_mm <= ry_a)
        in_top = (dy_mm < arch_cy) & (
            ((dx_mm / max(rx_a, 1e-3)) ** 2 + ((dy_mm - arch_cy) / max(arch_ry, 1e-3)) ** 2) <= 1.0
        )
        ap = in_rect | in_top

    if text_boxes:
        t_union = np.zeros((H, W), dtype=np.uint8)
        border_px = max(4, int(round(pad_px + 2.0 * ppm)))
        for tb in text_boxes:
            x1, y1, x2, y2 = tb["bbox_px"]
            px1 = max(border_px, int(round(pad_px + x1)))
            py1 = max(border_px, int(round(pad_px + y1)))
            px2 = min(W - border_px, int(round(pad_px + x2)))
            py2 = min(H - border_px, int(round(pad_px + y2)))
            if px2 > px1 and py2 > py1:
                t_union[py1:py2, px1:px2] = 1
        if t_union.any():
            r_px = max(3, int(round((text_margin_mm + expand_mm) * ppm)))
            k_rad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))
            t_dil = cv2.dilate(t_union, k_rad) > 0
            ys_raw = np.where(t_union > 0)[0]
            if len(ys_raw) > 0:
                raw_bot = int(ys_raw.max())
                if raw_bot > int(round(0.72 * H)):
                    bot_cap = min(H - border_px, raw_bot + max(2, int(round((2.0 + expand_mm) * ppm))))
                    t_dil[bot_cap + 1:, :] = False
            ap = ap | t_dil
            ys_t = np.where(t_dil)[0]
            if len(ys_t) > 0:
                bot_t = int(ys_t.max())
                if bot_t > int(round(0.72 * H)):
                    below_ap = ap[bot_t + 1:, :]
                    if below_ap.any():
                        rem_h_mm = (int(np.where(below_ap)[0].max()) + 1) / float(ppm)
                        if rem_h_mm <= 26.0:
                            ap[bot_t + 1:, :] = False
            r_sm = max(3, int(round(2.0 * ppm)))
            k_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sm + 1, 2 * r_sm + 1))
            ap = cv2.morphologyEx(
                ap.astype(np.uint8), cv2.MORPH_CLOSE, k_sm,
                borderType=cv2.BORDER_CONSTANT, borderValue=0,
            ) > 0

    # Strict post-dilation outer-rim clamp on all 4 edges + registration pinhole corners so edge-near OCR text
    # boxes can never breach outer rails or split the mat frame into disconnected L-shaped pieces!
    if shape not in (None, "", "none"):
        min_rail_px = max(pad_px + max(3, int(round(0.8 * ppm))), int(round(5.8 * ppm)))
        min_rail_px = min(min_rail_px, max(4, min(H, W) // 4))
        ap[:min_rail_px, :] = False
        ap[H - min_rail_px:, :] = False
        ap[:, :min_rail_px] = False
        ap[:, W - min_rail_px:] = False
        if pad_px >= int(round(4.0 * ppm)):
            pin_off = max(int(math.ceil(0.5 * 2.25 * float(ppm))) + 3, int(round(3.6 * float(ppm))))
            pin_clear_r = float(pin_off) * 0.0 + 3.2 * float(ppm)
            for pcx, pcy in ((pin_off, pin_off), (W - 1 - pin_off, H - 1 - pin_off)):
                ap[(xx - pcx) ** 2 + (yy - pcy) ** 2 <= (pin_clear_r * pin_clear_r)] = False

    return ap


def edt_diameter_mm(mask_bool, px_per_mm, ridge_snap=False):
    """Exact conservative physical inscribed diameter in mm via shifted Euclidean Distance Transform."""
    from scipy import ndimage
    m = mask_bool.astype(bool)
    if not np.any(m):
        return np.zeros(m.shape, dtype=np.float32)
    edt_px = ndimage.distance_transform_edt(np.pad(m, 1, constant_values=False))[1:-1, 1:-1]
    edt_eff = ndimage.maximum_filter(edt_px, size=3) if (ridge_snap and px_per_mm >= 8.0) else edt_px
    return (np.maximum(0.0, 2.0 * edt_eff - 1.0) / float(px_per_mm)).astype(np.float32)


def prune_sub_kerf_components_v6(mask_bool, px_per_mm, min_area_mm2=2.8, min_width_mm=0.88):
    """Drop isolated sub-kerf specks below physical cuttable area or inscribed diameter."""
    m = mask_bool.astype(bool)
    if not np.any(m):
        return m
    w_map = edt_diameter_mm(m, px_per_mm, ridge_snap=False)
    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    min_px = int(math.ceil(min_area_mm2 * (px_per_mm ** 2)))
    out = np.zeros_like(m, dtype=bool)
    for lid in range(1, num_l):
        if int(stats[lid, cv2.CC_STAT_AREA]) < min_px:
            continue
        cm = (labels == lid)
        if float(w_map[cm].max()) >= min_width_mm:
            out |= cm
    return out
