import os
"""Carve peel-safe, hairpin-free symmetrical filigree scrollwork into shadowbox frame margins."""
import sys

import cv2
import numpy as np
from scipy import ndimage

from .custom_frames_v2 import build_frame_aperture_window, resolve_frame_aperture_params  # noqa: E402
from .exact_frame_fit import fit_image_to_interior  # noqa: E402
from .geom_ops import _geodesic_bfs_dist_mm, _keep_largest_cc  # noqa: E402


def _disk(rad_px):
    r = max(1, int(round(rad_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _ellipse_mask(H, W, cx, cy, ax, ay, angle_deg):
    m = np.zeros((H, W), dtype=np.uint8)
    cv2.ellipse(m, (int(round(cx)), int(round(cy))), (max(2, int(round(ax))), max(2, int(round(ay)))), float(angle_deg), 0, 360, 1, -1)
    return m > 0


def _circle_mask(H, W, cx, cy, rad):
    """Draw a subpixel-centered exact Euclidean circular disk (perfect mirror symmetry & circularity)."""
    m = np.zeros((H, W), dtype=bool)
    rf = max(2.0, float(rad))
    cxf, cyf = float(cx), float(cy)
    x0 = max(0, int(np.floor(cxf - rf - 1.0)))
    x1 = min(W, int(np.ceil(cxf + rf + 2.0)))
    y0 = max(0, int(np.floor(cyf - rf - 1.0)))
    y1 = min(H, int(np.ceil(cyf + rf + 2.0)))
    if x1 > x0 and y1 > y0:
        yy, xx = np.ogrid[y0:y1, x0:x1]
        m[y0:y1, x0:x1] = ((xx.astype(np.float32) - cxf) ** 2 + (yy.astype(np.float32) - cyf) ** 2) <= (rf * rf)
    return m


def _diamond_mask(H, W, cx, cy, rx, ry, angle_deg):
    """Draw a crisp faceted convex Gatsby diamond (>=56 deg interior angles, zero blade hairpins)."""
    m = np.zeros((H, W), dtype=np.uint8)
    a_r = float(np.radians(angle_deg))
    ca, sa = float(np.cos(a_r)), float(np.sin(a_r))
    rxf, ryf = max(3.2, float(rx)), max(2.2, float(ry))
    loc = np.array([[rxf, 0.0], [0.0, ryf], [-rxf, 0.0], [0.0, -ryf]], dtype=np.float32)
    rot = np.column_stack([loc[:, 0] * ca - loc[:, 1] * sa + float(cx), loc[:, 0] * sa + loc[:, 1] * ca + float(cy)])
    cv2.fillConvexPoly(m, np.round(rot).astype(np.int32), 1)
    return m > 0


def _leaf_mask(H, W, cx, cy, ax, ay, angle_deg):
    """Draw a sculpted organic botanical laurel/almond leaf cutout."""
    m = np.zeros((H, W), dtype=np.uint8)
    _stamp_almond_leaf(m, cx, cy, angle_deg, max(3.2, float(ax)), max(2.0, float(ay)))
    return m > 0


def _pill_mask(H, W, cx, cy, ax, ay, angle_deg):
    """Draw an architectural Art Deco rounded pill-slot cutout with zero acute corners."""
    m = np.zeros((H, W), dtype=np.uint8)
    _stamp_pill_slot(m, cx, cy, angle_deg, max(3.2, float(ax)), max(1.8, float(ay)))
    return m > 0


def _swept_curve_mask(H, W, pts_xy, radii_px):
    """Render an exact subpixel Euclidean union of variable-radius disks swept along a smooth polyline."""
    m = np.zeros((H, W), dtype=bool)
    if len(pts_xy) == 0 or len(radii_px) == 0:
        return m
    pts = np.asarray(pts_xy, dtype=np.float32)
    rads = np.maximum(1.5, np.asarray(radii_px, dtype=np.float32))
    max_r = float(rads.max())
    x0 = max(0, int(np.floor(float(pts[:, 0].min()) - max_r - 1.0)))
    x1 = min(W, int(np.ceil(float(pts[:, 0].max()) + max_r + 2.0)))
    y0 = max(0, int(np.floor(float(pts[:, 1].min()) - max_r - 1.0)))
    y1 = min(H, int(np.ceil(float(pts[:, 1].max()) + max_r + 2.0)))
    if x1 <= x0 or y1 <= y0:
        return m
    yy, xx = np.mgrid[y0:y1, x0:x1]
    xx_f = xx.astype(np.float32)
    yy_f = yy.astype(np.float32)
    sub = np.zeros((y1 - y0, x1 - x0), dtype=bool)
    # Chunk sample points so intermediate 3D buffers stay tiny in RAM and cache-hot
    for i0 in range(0, len(pts), 24):
        p_ch = pts[i0:i0 + 24]
        r2_ch = (rads[i0:i0 + 24] ** 2)[None, None, :]
        dx = xx_f[:, :, None] - p_ch[None, None, :, 0]
        dy = yy_f[:, :, None] - p_ch[None, None, :, 1]
        sub |= ((dx * dx + dy * dy) <= r2_ch).any(axis=2)
    m[y0:y1, x0:x1] = sub
    return m


def _mask_area_and_width_mm(mask_bool, ppm_f):
    """Return (area_mm2, max_inscribed_width_mm) for a binary cutout mask."""
    area_px = int(mask_bool.sum())
    if area_px <= 0:
        return 0.0, 0.0
    area_mm2 = float(area_px) / (ppm_f * ppm_f)
    ys, xs = np.where(mask_bool)
    y0, y1 = max(0, int(ys.min()) - 1), min(mask_bool.shape[0], int(ys.max()) + 2)
    x0, x1 = max(0, int(xs.min()) - 1), min(mask_bool.shape[1], int(xs.max()) + 2)
    sub = np.pad(mask_bool[y0:y1, x0:x1].astype(np.uint8), 1, mode="constant", constant_values=0)
    edt_px = ndimage.distance_transform_edt(sub > 0)[1:-1, 1:-1]
    max_w_mm = max(0.0, 2.0 * float(edt_px.max()) - 1.0) / ppm_f
    return area_mm2, max_w_mm


def _build_filigree_safe_zone(frame_mask, ppm_f, pin_centers_mm=None, rim_margin_mm=3.2):
    """Build mirror-symmetric spandrel safe zone respecting aperture clearance, foam concealment, and pinholes."""
    H, W = frame_mask.shape
    fm_bool = np.asarray(frame_mask, dtype=bool)
    eff_rim = max(3.0, min(float(rim_margin_mm), 3.2)) if float(rim_margin_mm) <= 5.0 else float(rim_margin_mm)

    # Isolate the primary inner aperture void(s) so d_ap_mm measures pure distance from the aperture curve
    inv_u8 = (~fm_bool).astype(np.uint8)
    n_iv, iv_cc, iv_st, iv_cent = cv2.connectedComponentsWithStats(inv_u8, connectivity=8)
    inner_ap = np.zeros((H, W), dtype=bool)
    detected_pins = []
    pin_max_px = 12.0 * ppm_f * ppm_f
    corner_lim_px = 14.0 * ppm_f
    for cid in range(1, n_iv):
        area_c = int(iv_st[cid, cv2.CC_STAT_AREA])
        cx_c, cy_c = float(iv_cent[cid][0]), float(iv_cent[cid][1])
        is_corner = (cx_c < corner_lim_px or cx_c > float(W) - corner_lim_px) and (
            cy_c < corner_lim_px or cy_c > float(H) - corner_lim_px
        )
        if area_c <= pin_max_px and is_corner:
            detected_pins.append((cx_c / ppm_f, cy_c / ppm_f))
        elif area_c > pin_max_px:
            inner_ap |= (iv_cc == cid)
    if inner_ap.any():
        d_ap_mm = cv2.distanceTransform((~inner_ap).astype(np.uint8), cv2.DIST_L2, 5) / ppm_f
    else:
        d_ap_mm = cv2.distanceTransform(fm_bool.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f

    safe_zone = cv2.erode(
        fm_bool.astype(np.uint8),
        _disk(eff_rim * ppm_f),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0

    # Reserve a solid outer perimeter band so 3.0mm foam strips stay 100% concealed behind the mat border
    # (>= 6.6mm on 4in where oblique margin is 2.0mm; >= 7.5mm on 5x7/6in/8x8 where oblique margin is 2.5mm).
    min_dim_mm = min(float(W), float(H)) / ppm_f
    outer_band_mm = max(eff_rim, 6.6 if min_dim_mm < 115.0 else 7.5)
    ob_px = int(np.ceil(outer_band_mm * ppm_f))
    if ob_px > 0 and 2 * ob_px < min(H, W):
        safe_zone[:ob_px, :] = False
        safe_zone[H - ob_px:, :] = False
        safe_zone[:, :ob_px] = False
        safe_zone[:, W - ob_px:] = False

    # Protect >= 4.8mm radius around actual registration pinholes (never phantom holes in the spandrel center)
    pins = list(pin_centers_mm or []) or detected_pins
    if pins:
        yy, xx = np.mgrid[0:H, 0:W]
        for px_mm, py_mm in pins:
            safe_zone &= np.hypot(xx - float(px_mm) * ppm_f, yy - float(py_mm) * ppm_f) >= (4.8 * ppm_f)

    safe_zone &= np.fliplr(safe_zone)
    return safe_zone, ob_px, eff_rim, d_ap_mm


def _trace_medial_wing(q_dist_mm, start_x, start_y, horiz, is_top, ppm_f, min_r_mm=1.20, max_arc_mm=58.0):
    """Trace a Gaussian-smoothed medial ridge (s_mm, xs, ys, rs) along a spandrel wing."""
    H, W = q_dist_mm.shape
    mid_y, mid_x = H // 2, W // 2
    y_lo, y_hi = (0, mid_y) if is_top else (mid_y, H)
    raw = []
    if horiz:
        for xi in range(max(0, int(round(start_x))), mid_x):
            col = q_dist_mm[y_lo:y_hi, xi]
            if col.size == 0:
                break
            yi = y_lo + int(np.argmax(col))
            rl = float(col[yi - y_lo])
            if rl < min_r_mm:
                if raw:
                    break
                continue
            raw.append((float(xi), float(yi)))
    else:
        ys = range(max(0, int(round(start_y))), mid_y) if is_top else range(min(H - 1, int(round(start_y))), mid_y - 1, -1)
        for yi in ys:
            row = q_dist_mm[yi, :mid_x]
            if row.size == 0:
                break
            xi = int(np.argmax(row))
            rl = float(row[xi])
            if rl < min_r_mm:
                if raw:
                    break
                continue
            raw.append((float(xi), float(yi)))
    if len(raw) < 6:
        return None
    pts = np.asarray(raw, dtype=np.float32)
    sig = max(2.0, 1.8 * ppm_f)
    xs = ndimage.gaussian_filter1d(pts[:, 0], sigma=sig, mode="nearest")
    ys = ndimage.gaussian_filter1d(pts[:, 1], sigma=sig, mode="nearest")
    ds = np.hypot(np.diff(xs), np.diff(ys)) / ppm_f
    s_mm = np.concatenate([[0.0], np.cumsum(ds)])
    keep = s_mm <= float(max_arc_mm)
    xs, ys, s_mm = xs[keep], ys[keep], s_mm[keep]
    if len(xs) < 6:
        return None
    ixi = np.clip(np.round(xs).astype(np.int32), 0, W - 1)
    iyi = np.clip(np.round(ys).astype(np.int32), 0, H - 1)
    rs = q_dist_mm[iyi, ixi].astype(np.float32)
    valid_r = rs >= float(min_r_mm)
    if not valid_r.any():
        return None
    # Keep first contiguous run where rs >= min_r_mm
    first_ok = int(np.argmax(valid_r))
    bad_after = np.where(~valid_r[first_ok:])[0]
    last_ok = first_ok + int(bad_after[0]) if len(bad_after) > 0 else len(rs)
    if last_ok - first_ok < 6:
        return None
    xs, ys, rs = xs[first_ok:last_ok], ys[first_ok:last_ok], rs[first_ok:last_ok]
    s_mm = s_mm[first_ok:last_ok] - s_mm[first_ok]
    return {"s": s_mm, "x": xs, "y": ys, "r": rs}


def _analyze_quadrant_spandrel(safe_zone, d_ap_mm, ob_px, ppm_f, is_top, eff_web_mm):
    """Measure local corner spandrel geometry (diagonal depth, inscribed pocket, smoothed wings) for one quadrant."""
    H, W = safe_zone.shape
    mid_y, mid_x = H // 2, W // 2
    half_web_px = int(np.ceil((0.5 * float(eff_web_mm) + 0.35) * ppm_f))

    q_safe = np.zeros((H, W), dtype=bool)
    x_lim = max(1, mid_x - half_web_px)
    if is_top:
        y_lim = max(1, mid_y - half_web_px)
        q_safe[:y_lim, :x_lim] = safe_zone[:y_lim, :x_lim]
    else:
        y_lo = min(H - 1, mid_y + half_web_px)
        q_safe[y_lo:, :x_lim] = safe_zone[y_lo:, :x_lim]

    area_mm2 = float(int(q_safe.sum())) / (ppm_f * ppm_f)
    if area_mm2 < 95.0:
        return None
    q_dist_mm = cv2.distanceTransform(q_safe.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f
    flat_idx = int(np.argmax(q_dist_mm))
    icy_i, icx_i = divmod(flat_idx, W)
    max_r = float(q_dist_mm[icy_i, icx_i])
    if max_r < 3.6:
        return None

    ax_px = float(ob_px)
    ay_px = float(ob_px) if is_top else float(H - 1 - ob_px)
    sy = 1.0 if is_top else -1.0

    # March along the 45-degree corner bisector from A = (ax_px, ay_px) to find [r0_45, d45] inside q_safe
    max_diag_probe = min(float(W), float(H)) / ppm_f * 0.55
    r0_45, d45 = None, 0.0
    for d in np.linspace(0.0, max_diag_probe, int(round(max_diag_probe * 4.0)) + 1):
        px = int(round(ax_px + d * 0.70710678 * ppm_f))
        py = int(round(ay_px + sy * d * 0.70710678 * ppm_f))
        if 0 <= py < H and 0 <= px < W and q_safe[py, px]:
            if r0_45 is None:
                r0_45 = float(d)
            d45 = float(d)
        elif r0_45 is not None:
            break
    if r0_45 is None or (d45 - r0_45) < 9.5:
        return None

    # Detect wide rectangular mat borders (constant-width rails reaching midlines) so wings cap cleanly near corners
    col_mid = q_dist_mm[:mid_y, x_lim - 2] if is_top else q_dist_mm[mid_y:, x_lim - 2]
    row_mid = q_dist_mm[y_lim - 2, :mid_x] if is_top else q_dist_mm[y_lo + 1, :mid_x]
    is_rect = bool(
        col_mid.size > 0 and row_mid.size > 0
        and float(col_mid.max()) >= 0.65 * max_r
        and float(row_mid.max()) >= 0.65 * max_r
    )
    max_wing_mm = min(2.35 * d45, 0.34 * min(float(W), float(H)) / ppm_f) if is_rect else min(2.90 * d45, 72.0)

    # Start medial wing traces from the inscribed corner center so both arms are strictly balanced
    # For rectangular frames whose argmax can drift down a straight rail, anchor near the true 45-deg corner pocket
    if is_rect:
        diag_mid = 0.5 * (r0_45 + d45)
        sx = ax_px + diag_mid * 0.70710678 * ppm_f
        sy_p = ay_px + sy * diag_mid * 0.70710678 * ppm_f
    else:
        sx, sy_p = float(icx_i), float(icy_i)

    h_wing = _trace_medial_wing(q_dist_mm, sx, sy_p, horiz=True, is_top=is_top, ppm_f=ppm_f, min_r_mm=1.20, max_arc_mm=max_wing_mm)
    v_wing = _trace_medial_wing(q_dist_mm, sx, sy_p, horiz=False, is_top=is_top, ppm_f=ppm_f, min_r_mm=1.20, max_arc_mm=max_wing_mm)

    return {
        "is_top": is_top,
        "q_safe": q_safe,
        "q_dist_mm": q_dist_mm,
        "d_ap_mm": d_ap_mm,
        "ax_px": ax_px,
        "ay_px": ay_px,
        "sy": sy,
        "icx": sx,
        "icy": sy_p,
        "max_r": max_r,
        "r0_45": r0_45,
        "d45": d45,
        "area_mm2": area_mm2,
        "is_rect": is_rect,
        "h_wing": h_wing,
        "v_wing": v_wing,
    }


def _sweep_wing_motif(H, W, ppm_f, wing, s0_mm, s1_mm, profile_fn, bow_frac=0.0, inward_dir=(0.0, 0.0), max_r_cap=4.0):
    """Sweep a smooth variable-radius petal or laurel leaf along a traced medial wing over [s0_mm, s1_mm]."""
    if wing is None or s1_mm <= s0_mm + 2.5:
        return None
    s_arr, x_arr, y_arr, r_arr = wing["s"], wing["x"], wing["y"], wing["r"]
    if s0_mm >= float(s_arr[-1]) - 2.5:
        return None
    s_hi = min(float(s1_mm), float(s_arr[-1]))
    if s_hi <= s0_mm + 3.0:
        return None

    n_samp = max(24, int(round((s_hi - s0_mm) * 2.5)))
    s_q = np.linspace(s0_mm, s_hi, n_samp, dtype=np.float32)
    t_q = np.linspace(0.0, 1.0, n_samp, dtype=np.float32)
    xq = np.interp(s_q, s_arr, x_arr)
    yq = np.interp(s_q, s_arr, y_arr)
    rq_avail = np.interp(s_q, s_arr, r_arr)

    # Local unit normal along the wing curve for subtle organic paisley/laurel bow
    tx = np.gradient(xq)
    ty = np.gradient(yq)
    tn = np.maximum(1e-5, np.hypot(tx, ty))
    nx = -ty / tn
    ny = tx / tn
    # Align normal with requested inward_dir so top and side wings bow symmetrically
    if float(nx.mean() * inward_dir[0] + ny.mean() * inward_dir[1]) < 0.0:
        nx, ny = -nx, -ny

    rad_mm = np.asarray(profile_fn(t_q, rq_avail), dtype=np.float32)
    rad_mm = np.minimum(rad_mm, np.minimum(float(max_r_cap), rq_avail - 0.16))
    if float(rad_mm.min()) < 1.02 or float(rad_mm.max()) < 1.25:
        return None

    # Keep any lateral bow strictly within available slack (rq_avail - rad_mm - 0.16) so 0 pixels exit q_safe
    if abs(float(bow_frac)) > 1e-4:
        slack_mm = np.maximum(0.0, rq_avail - rad_mm - 0.18)
        bow_mm = np.clip(float(bow_frac) * np.sin(np.pi * t_q) * rq_avail, -slack_mm, slack_mm)
        xq = xq + bow_mm * ppm_f * nx
        yq = yq + bow_mm * ppm_f * ny

    pts = np.column_stack([xq, yq])
    return _swept_curve_mask(H, W, pts, rad_mm * ppm_f)


def _find_clear_wing_start(wing, occupied_dil_mask, s_min_mm=0.0):
    """Find the earliest arc position s_mm along wing where the medial point clears occupied_dil_mask."""
    if wing is None:
        return None
    H, W = occupied_dil_mask.shape
    s_arr, x_arr, y_arr = wing["s"], wing["x"], wing["y"]
    for idx in range(len(s_arr)):
        if float(s_arr[idx]) < float(s_min_mm):
            continue
        xi = min(W - 1, max(0, int(round(float(x_arr[idx])))))
        yi = min(H - 1, max(0, int(round(float(y_arr[idx])))))
        if not occupied_dil_mask[yi, xi]:
            return float(s_arr[idx])
    return None


def _keep_largest_component_bool(mask_bool):
    """Keep only the largest connected component of a candidate cutout mask so clipping never leaves crumbs."""
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return np.zeros_like(mask_bool, dtype=bool)
    if n_cc == 2:
        return mask_bool
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cc == best


def _generate_art_deco_quadrant(H, W, ppm_f, sp, rib_mm):
    """Generate a crisp stepped Gatsby Art Deco corner sunburst fan with constant-width parallel cardstock ribs."""
    q_safe = sp["q_safe"]
    ax_px, ay_px, sy = sp["ax_px"], sp["ay_px"], sp["sy"]
    d45 = float(sp["d45"])
    r0_45 = float(sp["r0_45"])
    # Add +0.35mm grid discretization margin over k_web so adjacent rays never 1-px touch after rasterization
    rib = max(2.25, float(rib_mm)) + 0.35
    k_fillet = _disk(0.55 * ppm_f)

    ys_q, xs_q = np.where(q_safe)
    y0, y1 = int(ys_q.min()), int(ys_q.max()) + 1
    x0, x1 = int(xs_q.min()), int(xs_q.max()) + 1
    yy, xx = np.mgrid[y0:y1, x0:x1]
    u = (xx.astype(np.float32) - ax_px) / ppm_f
    v = sy * (yy.astype(np.float32) - ay_px) / ppm_f
    r_grid = np.hypot(u, v)
    s_diag = (u + v) * np.float32(0.70710678)
    q_roi = q_safe[y0:y1, x0:x1]

    def _to_full(roi_mask):
        clean = cv2.morphologyEx((roi_mask & q_roi).astype(np.uint8), cv2.MORPH_OPEN, k_fillet) > 0
        if not clean.any():
            return None
        clean = _keep_largest_component_bool(clean)
        full = np.zeros((H, W), dtype=bool)
        full[y0:y1, x0:x1] = clean
        area_mm2, max_w = _mask_area_and_width_mm(full, ppm_f)
        if area_mm2 < 12.5 or max_w < 2.25:
            return None
        return full

    def _sector_ray_mask(th_lo_deg, th_hi_deg, inner_cond, r_cap_mm):
        """Carve one crisp architectural Deco ray between th_lo and th_hi with exact constant-width parallel ribs."""
        m = q_roi & inner_cond & (r_grid <= float(r_cap_mm))
        if th_lo_deg > 0.5:
            t_lo = np.deg2rad(float(th_lo_deg))
            # Signed perp distance from ray th_lo into sector (positive toward larger theta)
            d_lo = -u * np.sin(t_lo) + v * np.cos(t_lo)
            m &= (d_lo >= 0.5 * rib)
        else:
            m &= (v >= -0.01)
        if th_hi_deg < 89.5:
            t_hi = np.deg2rad(float(th_hi_deg))
            # Signed perp distance from ray th_hi into sector (positive toward smaller theta)
            d_hi = u * np.sin(t_hi) - v * np.cos(t_hi)
            m &= (d_hi >= 0.5 * rib)
        else:
            m &= (u >= -0.01)
        return _to_full(m)

    candidates = []

    if d45 >= 25.0 and not sp["is_rect"]:
        # 3-Tier Chrysler Building Stepped Sunburst: 1 Corner Keystone -> 3 Inner Fan Rays -> 5 Outer Sunburst Rays
        d1 = float(np.clip(0.22 * d45, 5.0, 7.2))
        r2 = float(np.clip(0.56 * d45, 14.8, 22.4))
        r_outer_wing = min(1.42 * d45, 56.0)
        r_outer_mid = min(1.24 * d45, 50.0)

        keystone = _to_full((u >= -0.01) & (v >= -0.01) & (s_diag <= d1))
        inner_cond_2 = (s_diag >= d1 + rib) & (r_grid <= r2)
        inner_3 = [
            _sector_ray_mask(0.0, 30.0, inner_cond_2, r2),
            _sector_ray_mask(30.0, 60.0, inner_cond_2, r2),
            _sector_ray_mask(60.0, 90.0, inner_cond_2, r2),
        ]
        inner_cond_3 = r_grid >= (r2 + rib)
        outer_5 = [
            _sector_ray_mask(0.0, 18.0, inner_cond_3, r_outer_wing),
            _sector_ray_mask(18.0, 36.0, inner_cond_3, r_outer_mid),
            _sector_ray_mask(36.0, 54.0, inner_cond_3, d45 + 6.0),
            _sector_ray_mask(54.0, 72.0, inner_cond_3, r_outer_mid),
            _sector_ray_mask(72.0, 90.0, inner_cond_3, r_outer_wing),
        ]
        # Prefer full 1+3+5 stepped fan; gracefully fall back to 1+3+outer_3 or 1+3+outer_wings
        if keystone is not None and all(m is not None for m in inner_3):
            if all(m is not None for m in outer_5):
                candidates.append([keystone] + inner_3 + outer_5)
            elif outer_5[0] is not None and outer_5[2] is not None and outer_5[4] is not None:
                candidates.append([keystone] + inner_3 + [outer_5[0], outer_5[2], outer_5[4]])
            elif outer_5[0] is not None and outer_5[4] is not None:
                candidates.append([keystone] + inner_3 + [outer_5[0], outer_5[4]])

    # Compact / medium spandrel (4in, 5x7 arch, 6in arch, rect22) & clean 2-tier fallback:
    # Tier 1 Corner Keystone + Tier 2 Bold 3-Ray Sunburst + optional symmetrical stepped wing finial bars!
    d1_c = float(np.clip(0.26 * d45, 4.2, 5.8))
    if r0_45 > 0.5:
        d1_c = max(d1_c, r0_45 + 3.8)
    r_wing_cap = min(1.38 * d45, 32.0) if not sp["is_rect"] else min(1.58 * d45, 29.0)
    r_center_cap = d45 + 6.0

    key_c = _to_full((u >= -0.01) & (v >= -0.01) & (s_diag <= d1_c))
    ray_cond = s_diag >= (d1_c + rib)
    rays_3 = [
        _sector_ray_mask(0.0, 30.0, ray_cond, r_wing_cap),
        _sector_ray_mask(30.0, 60.0, ray_cond, r_center_cap),
        _sector_ray_mask(60.0, 90.0, ray_cond, r_wing_cap),
    ]
    if key_c is not None and all(m is not None for m in rays_3):
        w_cond = (r_grid >= r_wing_cap + rib) & (r_grid <= r_wing_cap + rib + 9.5)
        w_top = _sector_ray_mask(0.0, 24.0, w_cond, r_wing_cap + rib + 9.5)
        w_lft = _sector_ray_mask(66.0, 90.0, w_cond, r_wing_cap + rib + 9.5)
        if w_top is not None and w_lft is not None:
            candidates.append([key_c] + rays_3 + [w_top, w_lft])
        candidates.append([key_c] + rays_3)
    elif all(m is not None for m in rays_3):
        candidates.append(rays_3)

    return candidates


def _build_lotus_ogee_petal(H, W, ppm_f, ax_px, ay_px, sy, r_near_mm, r_far_mm, max_half_w_mm, q_safe, excl_mask=None):
    """Sculpt a plump symmetrical lotus-ogee petal along the 45-degree corner bisector."""
    span_mm = float(r_far_mm) - float(r_near_mm)
    if span_mm < 4.5:
        return None
    n_pts = max(24, int(round(span_mm * 3.0)))
    t = np.linspace(0.0, 1.0, n_pts, dtype=np.float32)
    # r runs from r_far (broad lotus belly near aperture) toward r_near (graceful pointed lotus crown near corner)
    r_q = float(r_far_mm) - t * span_mm
    c45 = np.float32(0.70710678)
    xq = ax_px + r_q * c45 * ppm_f
    yq = ay_px + sy * r_q * c45 * ppm_f
    # Plump lotus belly at t ~ 0.30 tapering smoothly to a rounded lotus tip (r >= 1.15mm -> 0 hairpins)
    r_tip = max(1.15, min(1.42, 0.36 * float(max_half_w_mm)))
    r_base = max(1.22, min(1.75, 0.50 * float(max_half_w_mm)))
    bell = np.maximum(0.0, np.sin(np.pi * (t ** 0.78))) ** 0.85
    rad_mm = r_tip + (float(max_half_w_mm) - r_tip) * bell
    rad_mm = np.maximum(rad_mm, r_base * (1.0 - np.clip(t / 0.25, 0.0, 1.0)) + r_tip * np.clip(t / 0.25, 0.0, 1.0))

    # Clamp radii smoothly against q_safe (and optional excl_mask) clearance so petal stays 100% unclipped & rib-safe
    allow = q_safe & (~excl_mask) if excl_mask is not None else q_safe
    q_dist = cv2.distanceTransform(allow.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f
    ixi = np.clip(np.round(xq).astype(np.int32), 0, W - 1)
    iyi = np.clip(np.round(yq).astype(np.int32), 0, H - 1)
    avail = q_dist[iyi, ixi].astype(np.float32)
    rad_mm = np.minimum(rad_mm, avail - 0.18)
    valid = rad_mm >= 1.10
    if int(valid.sum()) < 8:
        return None
    pts = np.column_stack([xq[valid], yq[valid]])
    m = _swept_curve_mask(H, W, pts, rad_mm[valid] * ppm_f) & allow
    m = _keep_largest_component_bool(m)
    area_mm2, max_w = _mask_area_and_width_mm(m, ppm_f)
    if area_mm2 < 14.0 or max_w < 2.4:
        return None
    return m


def _build_corner_lotus_trefoil(H, W, ppm_f, ax_px, ay_px, sy, r0_45, r_crown_end, q_safe):
    """Sculpt a graceful pointed lotus-bud crown nestled diagonally into the corner apex (never a blunt club or bare dot)."""
    span = float(r_crown_end) - float(r0_45)
    if span < 5.5:
        return None
    q_dist = cv2.distanceTransform(q_safe.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f
    m_tot = np.zeros((H, W), dtype=bool)
    # Sculpted 3-petal lotus fleur-de-lis: crisp pointed center bud along 45 deg + two slender curled side sepals
    for ang_deg, r_lo_off, r_hi_sc, w_base, w_peak in (
        (45.0, 1.8, 0.96, 1.12, 2.05),
        (27.0, 3.4, 0.88, 1.05, 1.38),
        (63.0, 3.4, 0.88, 1.05, 1.38),
    ):
        a_r = np.deg2rad(ang_deg)
        ca, sa = float(np.cos(a_r)), float(np.sin(a_r))
        r_lo = float(r0_45) + r_lo_off
        r_hi = float(r_crown_end) * r_hi_sc - 1.35
        if r_hi <= r_lo + 1.8:
            continue
        t = np.linspace(0.0, 1.0, 22, dtype=np.float32)
        r_q = r_lo + t * (r_hi - r_lo)
        xq = ax_px + r_q * ca * ppm_f
        yq = ay_px + sy * r_q * sa * ppm_f
        ixi = np.clip(np.round(xq).astype(np.int32), 0, W - 1)
        iyi = np.clip(np.round(yq).astype(np.int32), 0, H - 1)
        avail = q_dist[iyi, ixi].astype(np.float32)
        sc = float(np.clip(span / 9.2, 0.82, 1.24))
        # Taper cleanly toward the corner apex (t=0) and flare into a graceful lotus base near t=0.62
        bell = np.maximum(0.0, np.sin(np.pi * (t ** 0.82))) ** 0.78
        r_prof = (w_base + (w_peak - w_base) * bell) * np.float32(sc)
        r_eff = np.minimum(r_prof, avail - 0.35)
        ok = r_eff >= 1.05
        if int(ok.sum()) >= 5:
            m_tot |= _swept_curve_mask(H, W, np.column_stack([xq[ok], yq[ok]]), r_eff[ok] * ppm_f)

    m_tot = cv2.morphologyEx((m_tot & q_safe).astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.55 * ppm_f)) > 0
    m_tot = cv2.morphologyEx(m_tot.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.45 * ppm_f)) > 0
    m_tot = _keep_largest_component_bool(m_tot & q_safe)
    area_mm2, max_w = _mask_area_and_width_mm(m_tot, ppm_f)
    if area_mm2 < 16.0 or max_w < 2.5:
        return None
    return m_tot


def _generate_mandala_quadrant(H, W, ppm_f, sp, rib_mm):
    """Generate a concentric 3- to 7-petal scalloped corner lotus fan & curved paisley flourish (zero lonely dots)."""
    q_safe = sp["q_safe"]
    ax_px, ay_px, sy = sp["ax_px"], sp["ay_px"], sp["sy"]
    d45, r0_45 = float(sp["d45"]), float(sp["r0_45"])
    rib = max(2.25, float(rib_mm)) + 0.30
    k_rib = _disk(rib * ppm_f)
    h_wing, v_wing = sp["h_wing"], sp["v_wing"]

    core_pieces = []
    occ = np.zeros((H, W), dtype=bool)
    occ_dil = np.zeros((H, W), dtype=bool)

    # 1) Central lotus crown + ogee lotus petal along the 45-degree corner bisector (strictly rib-separated)
    if d45 >= 22.5 and not sp["is_rect"]:
        r_crown_end = float(np.clip(0.36 * d45, 8.2, 13.0))
        crown = _build_corner_lotus_trefoil(H, W, ppm_f, ax_px, ay_px, sy, r0_45, r_crown_end, q_safe)
        if crown is not None:
            core_pieces.append(crown)
            occ |= crown
            occ_dil = cv2.dilate(occ.astype(np.uint8), k_rib) > 0
            petal_start = r_crown_end + rib + 0.25
        else:
            petal_start = r0_45 + 1.2
        c_petal = _build_lotus_ogee_petal(
            H, W, ppm_f, ax_px, ay_px, sy,
            petal_start, d45 - 0.35, float(np.clip(0.21 * d45, 2.5, 4.6)), q_safe,
            excl_mask=occ_dil if occ_dil.any() else None,
        )
        if c_petal is not None and not (c_petal & occ_dil).any():
            core_pieces.append(c_petal)
            occ |= c_petal
            occ_dil = cv2.dilate(occ.astype(np.uint8), k_rib) > 0
    else:
        c_petal = _build_lotus_ogee_petal(
            H, W, ppm_f, ax_px, ay_px, sy,
            r0_45 + 1.0, d45 - 0.35, float(np.clip(0.24 * d45, 2.3, 3.8)), q_safe,
        )
        if c_petal is not None:
            core_pieces.append(c_petal)
            occ |= c_petal
            occ_dil = cv2.dilate(occ.astype(np.uint8), k_rib) > 0

    if not core_pieces:
        return []

    def _paisley_profile(t, r_avail, max_head_mm):
        # Plump bulbous paisley/lotus head at t ~ 0.24 gracefully tapering into a curved finial tip >= 1.15mm
        r_head = np.minimum(r_avail - 0.18, float(max_head_mm))
        r_tip = np.minimum(r_avail - 0.18, np.maximum(1.15, 0.42 * r_head))
        envelope = np.maximum(0.0, np.sin(np.pi * (t ** 0.62))) ** 0.72
        return np.maximum(1.14, r_tip + (r_head - r_tip) * envelope)

    # 2) Sweep concentric curved lotus/paisley wing pairs along BOTH h_wing and v_wing (max 2 lush pairs -> zero thin midpoint slivers)
    wing_pairs = []
    s_cur_h = _find_clear_wing_start(h_wing, occ_dil, s_min_mm=0.0)
    s_cur_v = _find_clear_wing_start(v_wing, occ_dil, s_min_mm=0.0)
    max_wing_tiers = 2

    for tier in range(max_wing_tiers):
        if s_cur_h is None or s_cur_v is None:
            break
        len_mm = float(np.clip((0.54 if tier == 0 else 0.40) * d45, 8.2 if tier == 0 else 6.8, 19.0 if tier == 0 else 14.0))
        head_cap = float(np.clip((0.175 if tier == 0 else 0.135) * d45, 2.1 if tier == 0 else 1.70, 4.1 if tier == 0 else 3.0))

        mh_ok, mv_ok = None, None
        s_end_h, s_end_v = s_cur_h, s_cur_v
        for slip in (0.0, 1.0, 2.0, 3.0, 4.2):
            sh0 = s_cur_h + slip
            sv0 = s_cur_v + slip
            avail_len_h = float(h_wing["s"][-1]) - sh0
            avail_len_v = float(v_wing["s"][-1]) - sv0
            eff_len = min(len_mm, max(0.0, min(avail_len_h, avail_len_v)))
            if eff_len < 5.5:
                continue
            mh = _sweep_wing_motif(
                H, W, ppm_f, h_wing, sh0, sh0 + eff_len,
                lambda t, ra, hc=head_cap: _paisley_profile(t, ra, hc),
                bow_frac=0.14, inward_dir=(0.0, sy), max_r_cap=head_cap,
            )
            mv = _sweep_wing_motif(
                H, W, ppm_f, v_wing, sv0, sv0 + eff_len,
                lambda t, ra, hc=head_cap: _paisley_profile(t, ra, hc),
                bow_frac=0.14, inward_dir=(1.0, 0.0), max_r_cap=head_cap,
            )
            if mh is None or mv is None:
                continue
            mh = _keep_largest_component_bool(mh & q_safe)
            mv = _keep_largest_component_bool(mv & q_safe)
            if (mh & occ_dil).any() or (mv & occ_dil).any():
                continue
            if ((cv2.dilate(mh.astype(np.uint8), k_rib) > 0) & mv).any():
                continue
            ah, wh = _mask_area_and_width_mm(mh, ppm_f)
            av, wv = _mask_area_and_width_mm(mv, ppm_f)
            if ah >= 16.0 and av >= 16.0 and wh >= 2.4 and wv >= 2.4:
                mh_ok, mv_ok = mh, mv
                s_end_h = sh0 + eff_len
                s_end_v = sv0 + eff_len
                break
        if mh_ok is None or mv_ok is None:
            break
        wing_pairs.append([mh_ok, mv_ok])
        occ |= mh_ok | mv_ok
        occ_dil = cv2.dilate(occ.astype(np.uint8), k_rib) > 0
        s_cur_h = _find_clear_wing_start(h_wing, occ_dil, s_min_mm=s_end_h + 0.5)
        s_cur_v = _find_clear_wing_start(v_wing, occ_dil, s_min_mm=s_end_v + 0.5)

    # 3) On spacious 8x8 oval/scalloped corners, add twin sculpted inner lotus side-petals hugging the central lotus
    inner_accent = None
    if d45 >= 33.0 and not sp["is_rect"]:
        allow_acc = q_safe & (~occ_dil)
        acc_dist = cv2.distanceTransform(allow_acc.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f
        acc_pair = []
        for ang_deg in (27.0, 63.0):
            a_r = np.deg2rad(ang_deg)
            ca, sa = float(np.cos(a_r)), float(np.sin(a_r))
            r_vals = np.linspace(0.42 * d45, 0.96 * d45, 36, dtype=np.float32)
            xq = ax_px + r_vals * ca * ppm_f
            yq = ay_px + sy * r_vals * sa * ppm_f
            ixi = np.clip(np.round(xq).astype(np.int32), 0, W - 1)
            iyi = np.clip(np.round(yq).astype(np.int32), 0, H - 1)
            av_a = acc_dist[iyi, ixi]
            ok_a = av_a >= 1.25
            if int(ok_a.sum()) < 8:
                continue
            idx_ok = np.where(ok_a)[0]
            # Keep longest contiguous segment inside allow_acc
            xq_s, yq_s, av_s = xq[idx_ok[0]:idx_ok[-1] + 1], yq[idx_ok[0]:idx_ok[-1] + 1], av_a[idx_ok[0]:idx_ok[-1] + 1]
            if len(xq_s) < 8:
                continue
            t_a = np.linspace(0.0, 1.0, len(xq_s), dtype=np.float32)
            rad_a = np.minimum(av_s - 0.18, 1.20 + 1.85 * (np.maximum(0.0, np.sin(np.pi * (t_a ** 0.72))) ** 0.75))
            ok_r = rad_a >= 1.12
            if int(ok_r.sum()) < 6:
                continue
            ma = _keep_largest_component_bool(_swept_curve_mask(H, W, np.column_stack([xq_s[ok_r], yq_s[ok_r]]), rad_a[ok_r] * ppm_f) & allow_acc)
            aa, wa = _mask_area_and_width_mm(ma, ppm_f)
            if aa >= 18.0 and wa >= 2.5 and not (ma & occ_dil).any():
                acc_pair.append(ma)
        if len(acc_pair) == 2 and not ((cv2.dilate(acc_pair[0].astype(np.uint8), k_rib) > 0) & acc_pair[1]).any():
            inner_accent = acc_pair

    if not wing_pairs:
        return []

    full_motif = list(core_pieces)
    for wp in wing_pairs:
        full_motif.extend(wp)
    if inner_accent is not None:
        return [full_motif + inner_accent, full_motif]
    return [full_motif]


def _build_curved_leaf_spine(p0_xy, p1_xy, bow_frac=0.0, s_frac=0.0, inward_dir=None, n_pts=32):
    """Build a smooth organic curved or slight S-curve leaf spine from stem base p0_xy to pointed apex p1_xy."""
    p0 = np.asarray(p0_xy, dtype=np.float32)
    p1 = np.asarray(p1_xy, dtype=np.float32)
    dv = p1 - p0
    L = float(np.hypot(dv[0], dv[1]))
    if L < 1e-3:
        return np.empty((0, 2), dtype=np.float32)
    tx, ty = float(dv[0]) / L, float(dv[1]) / L
    nx, ny = -ty, tx
    if inward_dir is not None and (nx * float(inward_dir[0]) + ny * float(inward_dir[1])) < 0.0:
        nx, ny = -nx, -ny
    u = np.linspace(0.0, 1.0, max(16, int(n_pts)), dtype=np.float32)
    lat = L * (float(bow_frac) * np.sin(np.pi * u) + float(s_frac) * np.sin(2.0 * np.pi * u))
    xs = p0[0] + u * dv[0] + lat * nx
    ys = p0[1] + u * dv[1] + lat * ny
    return np.column_stack([xs, ys]).astype(np.float32)


def _lanceolate_leaf_mask(H, W, ppm_f, spine_pts_px, max_half_w_mm, belly_asym=0.28, q_safe=None):
    """Render an unclipped, subpixel-accurate, sharp-pointed lanceolate/vesica laurel leaf along spine_pts_px."""
    pts = np.asarray(spine_pts_px, dtype=np.float32)
    if len(pts) < 8:
        return None
    ds = np.hypot(np.diff(pts[:, 0]), np.diff(pts[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    L_px = float(s[-1])
    L_mm = L_px / max(float(ppm_f), 1e-6)
    if L_mm < 5.2:
        return None
    u = (s / L_px).astype(np.float32)

    # Keep apex interior angle >= ~42 deg (zero <28 deg blade hairpins) while staying sleekly lanceolate (not oval)
    hw_mm = float(np.clip(max_half_w_mm, max(1.30, 0.148 * L_mm), min(3.80, 0.245 * L_mm)))
    if hw_mm * 2.0 < 2.55:
        return None

    # Pointed almond-vesica / teardrop laurel profile: zero semicircular endcaps, fuller lower-mid belly, sharp apex
    raw_w = np.sin(np.pi * u) * (1.0 + float(belly_asym) * (0.5 - u))
    raw_max = float(raw_w.max())
    if raw_max <= 1e-5:
        return None
    w_px = (raw_w / raw_max) * (hw_mm * float(ppm_f))
    w_px[0] = 0.0
    w_px[-1] = 0.0

    tx = np.gradient(pts[:, 0])
    ty = np.gradient(pts[:, 1])
    tn = np.maximum(1e-5, np.hypot(tx, ty))
    nx = -ty / tn
    ny = tx / tn

    left = np.column_stack([pts[:, 0] + w_px * nx, pts[:, 1] + w_px * ny])
    right = np.column_stack([pts[:, 0] - w_px * nx, pts[:, 1] - w_px * ny])
    poly = np.vstack([left, right[-2:0:-1]])

    if (
        float(poly[:, 0].min()) < 0.0 or float(poly[:, 0].max()) >= float(W - 1)
        or float(poly[:, 1].min()) < 0.0 or float(poly[:, 1].max()) >= float(H - 1)
    ):
        return None

    # Exact subpixel rasterization (1/16 px precision via shift=4) preserves razor-crisp pointed leaf tips
    canvas = np.zeros((H, W), dtype=np.uint8)
    poly_sub = np.round(poly * 16.0).astype(np.int32)
    cv2.fillPoly(canvas, [poly_sub], 1, shift=4)
    m = canvas > 0
    if not m.any():
        return None
    if q_safe is not None and (m & (~q_safe)).any():
        return None
    m = _keep_largest_component_bool(m)
    area_mm2, max_w_mm = _mask_area_and_width_mm(m, ppm_f)
    if area_mm2 < 16.0 or max_w_mm < 2.45:
        return None
    return m


def _wing_point_and_frame(wing, s_mm, inward_dir):
    """Return (x_px, y_px, tx, ty, nx, ny, r_avail_mm) at arc position s_mm along a traced spandrel wing."""
    s_arr, x_arr, y_arr, r_arr = wing["s"], wing["x"], wing["y"], wing["r"]
    s_c = float(np.clip(s_mm, float(s_arr[0]), float(s_arr[-1])))
    x = float(np.interp(s_c, s_arr, x_arr))
    y = float(np.interp(s_c, s_arr, y_arr))
    r_av = float(np.interp(s_c, s_arr, r_arr))
    s_lo = max(float(s_arr[0]), s_c - 1.5)
    s_hi = min(float(s_arr[-1]), s_c + 1.5)
    dx = float(np.interp(s_hi, s_arr, x_arr)) - float(np.interp(s_lo, s_arr, x_arr))
    dy = float(np.interp(s_hi, s_arr, y_arr)) - float(np.interp(s_lo, s_arr, y_arr))
    dn = max(1e-5, float(np.hypot(dx, dy)))
    tx, ty = dx / dn, dy / dn
    nx, ny = -ty, tx
    if (nx * float(inward_dir[0]) + ny * float(inward_dir[1])) < 0.0:
        nx, ny = -nx, -ny
    return x, y, tx, ty, nx, ny, r_av


def _try_fit_lanceolate_leaf(
    H, W, ppm_f, q_safe, excl_mask,
    cx_px, cy_px, dir_x, dir_y, len_mm, hw_mm,
    bow_frac=0.0, s_frac=0.0, inward_dir=None, belly_asym=0.28,
    scales=(1.0, 0.93, 0.86, 0.80, 0.74),
):
    """Fit a sharp-pointed curved lanceolate leaf centered at (cx_px, cy_px) strictly inside q_safe and clear of excl_mask."""
    dn = max(1e-5, float(np.hypot(dir_x, dir_y)))
    ux, uy = float(dir_x) / dn, float(dir_y) / dn
    for sc in scales:
        hl_px = 0.5 * float(len_mm) * float(sc) * float(ppm_f)
        p0 = (float(cx_px) - hl_px * ux, float(cy_px) - hl_px * uy)
        p1 = (float(cx_px) + hl_px * ux, float(cy_px) + hl_px * uy)
        spine = _build_curved_leaf_spine(p0, p1, bow_frac=bow_frac, s_frac=s_frac, inward_dir=inward_dir, n_pts=32)
        m = _lanceolate_leaf_mask(
            H, W, ppm_f, spine, float(hw_mm) * float(sc), belly_asym=belly_asym, q_safe=q_safe,
        )
        if m is None:
            continue
        if excl_mask is not None and (m & excl_mask).any():
            continue
        return m
    return None


def _generate_botanical_quadrant(H, W, ppm_f, sp, rib_mm):
    """Generate sculpted sharp-pointed lanceolate laurel sprays arranged in alternating paired boughs along spandrels."""
    q_safe = sp["q_safe"]
    ax_px, ay_px, sy = sp["ax_px"], sp["ay_px"], sp["sy"]
    d45, r0_45 = float(sp["d45"]), float(sp["r0_45"])
    rib = max(2.05, float(rib_mm)) + 0.22
    k_rib = _disk(rib * ppm_f)
    h_wing, v_wing = sp["h_wing"], sp["v_wing"]
    c45 = 0.70710678

    # 1) Primary diagonal corner crown laurel leaf pointing crisply INTO corner apex A along 45 deg
    avail_diag = max(0.0, d45 - r0_45)
    if avail_diag < 9.0:
        return []
    crown_len = float(np.clip(0.62 * avail_diag if d45 < 29.0 else 0.44 * avail_diag, 8.8, 17.5))
    crown_hw = float(np.clip(0.180 * crown_len, 1.65, 3.15))
    corner_leaf = None
    r_tip_base = max(r0_45 + 0.65, 0.04 * d45)
    r_crown_end = r_tip_base + crown_len
    for r_off in (0.0, 0.5, 1.1, 1.8):
        r_tip = r_tip_base + r_off
        r_mid = r_tip + 0.5 * crown_len
        if r_mid + 0.38 * crown_len > d45 - 0.5:
            r_mid = 0.5 * (r_tip + d45 - 0.5)
        cx_c = ax_px + r_mid * c45 * ppm_f
        cy_c = ay_px + sy * r_mid * c45 * ppm_f
        # Spine runs from inner arch base toward outer corner apex A so the sharper tip points into corner A
        corner_leaf = _try_fit_lanceolate_leaf(
            H, W, ppm_f, q_safe, None,
            cx_c, cy_c, -c45, -sy * c45, crown_len, crown_hw,
            bow_frac=0.0, s_frac=0.0, belly_asym=0.26,
            scales=(1.0, 0.94, 0.88, 0.82, 0.76, 0.70),
        )
        if corner_leaf is not None:
            r_crown_end = r_mid + 0.5 * crown_len
            break
    if corner_leaf is None:
        return []

    core_leaves = [corner_leaf]
    occ = corner_leaf.copy()
    occ_dil = cv2.dilate(occ.astype(np.uint8), k_rib) > 0

    def _fit_wing_leaf(
        wing, s_center_mm, inward_dir, len_mm, hw_mm, tilt_deg, lat_off_mm, bow_frac, s_frac,
        scales=(1.0, 0.94, 0.88, 0.82, 0.76, 0.70),
    ):
        if wing is None or s_center_mm < 0.0 or s_center_mm > float(wing["s"][-1]) + 1.5:
            return None
        wx, wy, tx, ty, nx, ny, _ = _wing_point_and_frame(wing, s_center_mm, inward_dir)
        # Rotate wing tangent relative to inward_dir (negative tilt leans toward outer border; positive hugs inner arch)
        tr = float(np.deg2rad(tilt_deg))
        ct, st_r = float(np.cos(tr)), float(np.sin(tr))
        dx = ct * tx + st_r * nx
        dy = ct * ty + st_r * ny
        cx = wx + float(lat_off_mm) * float(ppm_f) * nx
        cy = wy + float(lat_off_mm) * float(ppm_f) * ny
        return _try_fit_lanceolate_leaf(
            H, W, ppm_f, q_safe, occ_dil,
            cx, cy, dx, dy, len_mm, hw_mm,
            bow_frac=bow_frac, s_frac=s_frac, inward_dir=inward_dir, belly_asym=0.28,
            scales=scales,
        )

    def _commit_sym_pair(mh, mv):
        nonlocal occ, occ_dil
        if mh is None or mv is None:
            return False
        if (mh & occ_dil).any() or (mv & occ_dil).any():
            return False
        if ((cv2.dilate(mh.astype(np.uint8), k_rib) > 0) & mv).any():
            return False
        occ |= mh | mv
        occ_dil = cv2.dilate(occ.astype(np.uint8), k_rib) > 0
        return True

    # Optional inner diagonal companion laurel leaf on spacious oval/scalloped corners (d45 >= 29mm)
    # Tightly chained ~2.5mm behind the outer corner leaf along 45 deg so zero >6mm neighbor gaps ever appear!
    if d45 >= 29.0 and not sp["is_rect"] and (d45 - r_crown_end) >= (rib + 7.5):
        in_len = float(np.clip(d45 - r_crown_end - rib - 1.6, 9.5, 16.5))
        in_hw = float(np.clip(0.185 * in_len, 1.85, 3.05))
        for r_gap in (0.6, 1.3, 2.0):
            r_in_mid = r_crown_end + rib + r_gap + 0.5 * in_len
            if r_in_mid + 0.40 * in_len > d45 - 0.5:
                r_in_mid = 0.5 * (r_crown_end + rib + d45 - 0.5)
            cxi = ax_px + r_in_mid * c45 * ppm_f
            cyi = ay_px + sy * r_in_mid * c45 * ppm_f
            in_leaf = _try_fit_lanceolate_leaf(
                H, W, ppm_f, q_safe, occ_dil,
                cxi, cyi, -c45, -sy * c45, in_len, in_hw,
                bow_frac=0.0, s_frac=0.0, belly_asym=0.24,
                scales=(1.0, 0.93, 0.86, 0.79, 0.72),
            )
            if in_leaf is not None:
                core_leaves.append(in_leaf)
                occ |= in_leaf
                occ_dil = cv2.dilate(occ.astype(np.uint8), k_rib) > 0
                break

    # 2) Alternating paired laurel sprays sweeping gracefully ALONG the arch/oval spandrel contour
    #    Note: bow_frac < 0 arches the leaf spine gracefully OVER the convex aperture rim (away from inward_dir)!
    wing_pairs = []
    if h_wing is not None and v_wing is not None:
        hw_len = float(h_wing["s"][-1])
        vw_len = float(v_wing["s"][-1])

        # Stage 2a: Primary inner-corner flanking laurel pair right beside the corner crown leaf
        # (staggered tightly along the outer border & arch contour so the corner reads as a cohesive 3-leaf bouquet!)
        s_start_h = _find_clear_wing_start(h_wing, occ_dil, s_min_mm=0.0)
        s_start_v = _find_clear_wing_start(v_wing, occ_dil, s_min_mm=0.0)
        if s_start_h is None:
            s_start_h = 0.0
        if s_start_v is None:
            s_start_v = 0.0

        n_tiers = 2 if d45 < 24.5 else (3 if d45 < 34.0 else 4)
        s_cur_h = float(s_start_h)
        s_cur_v = float(s_start_v)
        prev_end_h, prev_end_v = 0.0, 0.0

        for tier in range(n_tiers):
            if tier > 0 and (s_cur_h > prev_end_h + rib + 4.8 or s_cur_v > prev_end_v + rib + 4.8):
                break
            scale_t = max(0.58, 1.0 - 0.16 * tier)
            if d45 < 24.5:
                # Medium/compact arch spandrels (4x4, 5x7, 6x6 arch): lush 2-tier sweeping laurel spray (5 leaves/corner!)
                base_len = 12.2 if tier == 0 else 9.8
                len_mm = float(np.clip(base_len * (d45 / 20.8), 7.8 if tier == 0 else 6.8, 13.6 if tier == 0 else 11.0))
            else:
                len_mm = float(np.clip(0.42 * d45 * scale_t, 9.2 if tier == 0 else 7.8, 17.0 * scale_t))
            hw_mm = float(np.clip((0.200 if d45 < 24.5 else 0.184) * len_mm, 1.62, 3.15 * scale_t))

            r_av_h = float(np.interp(min(hw_len, s_cur_h + 0.40 * len_mm), h_wing["s"], h_wing["r"]))
            r_av_v = float(np.interp(min(vw_len, s_cur_v + 0.40 * len_mm), v_wing["s"], v_wing["r"]))
            min_r_here = min(r_av_h, r_av_v)

            # On spacious wide wing sections (r_avail >= 6.8 mm on 5x7_oval / 8x8_oval / 8x8_scalloped),
            # carve true double-sided alternating paired laurel leaves straddling the curved cardstock stem!
            if tier <= 1 and min_r_here >= 6.8 and d45 >= 25.5 and not sp["is_rect"]:
                placed_any_dbl = False
                for lat_sign, tilt_d, s_stag, bow_f, s_f in (
                    (-0.38, -14.0, 0.0, -0.09, 0.03),
                    (0.38, 16.0, 0.26 * len_mm, -0.11, -0.03),
                ):
                    mh_d, mv_d = None, None
                    for slip in (0.0, 1.0, 2.0, 3.2, 4.5):
                        sh_c = s_cur_h + s_stag + 0.40 * len_mm + slip
                        sv_c = s_cur_v + s_stag + 0.40 * len_mm + slip
                        if sh_c > hw_len - 1.0 or sv_c > vw_len - 1.0:
                            continue
                        lat_h = lat_sign * float(np.interp(min(hw_len, sh_c), h_wing["s"], h_wing["r"]))
                        lat_v = lat_sign * float(np.interp(min(vw_len, sv_c), v_wing["s"], v_wing["r"]))
                        cand_h = _fit_wing_leaf(h_wing, sh_c, (0.0, sy), len_mm * 0.90, hw_mm * 0.92, tilt_d, lat_h, bow_f, s_f)
                        cand_v = _fit_wing_leaf(v_wing, sv_c, (1.0, 0.0), len_mm * 0.90, hw_mm * 0.92, tilt_d, lat_v, bow_f, s_f)
                        if _commit_sym_pair(cand_h, cand_v):
                            mh_d, mv_d = cand_h, cand_v
                            prev_end_h = max(prev_end_h, sh_c + 0.40 * len_mm)
                            prev_end_v = max(prev_end_v, sv_c + 0.40 * len_mm)
                            break
                    if mh_d is not None and mv_d is not None:
                        wing_pairs.append([mh_d, mv_d])
                        placed_any_dbl = True
                if placed_any_dbl:
                    nxt_h = _find_clear_wing_start(h_wing, occ_dil, s_min_mm=prev_end_h - 1.5)
                    nxt_v = _find_clear_wing_start(v_wing, occ_dil, s_min_mm=prev_end_v - 1.5)
                    if nxt_h is None or nxt_v is None:
                        break
                    s_cur_h, s_cur_v = float(nxt_h), float(nxt_v)
                    continue

            # Alternating graceful laurel feathering curving OVER the arch contour (bow_frac < 0):
            # tier 0 angles gently outward-arching; tier 1 sweeps sleekly inward hugging the arch curve!
            if tier % 2 == 0:
                tilt_opts = (6.0, 2.0, -4.0, 10.0)
                lat_opts = (-0.06, 0.04, -0.14) if min_r_here >= 4.0 else (0.0, -0.06)
                bow_f, s_f = -0.13, 0.038
            else:
                tilt_opts = (-5.0, 0.0, 5.0, -9.0)
                lat_opts = (0.02, -0.04, 0.08)
                bow_f, s_f = -0.11, -0.032

            mh_ok, mv_ok = None, None
            end_h, end_v = s_cur_h, s_cur_v
            for slip in (0.0, 0.9, 1.8, 2.8, 3.8, -0.8):
                sh_c = s_cur_h + 0.42 * len_mm + slip
                sv_c = s_cur_v + 0.42 * len_mm + slip
                if sh_c < 1.0 or sv_c < 1.0 or sh_c > hw_len + 1.2 or sv_c > vw_len + 1.2:
                    continue
                rh_c = float(np.interp(min(hw_len, sh_c), h_wing["s"], h_wing["r"]))
                rv_c = float(np.interp(min(vw_len, sv_c), v_wing["s"], v_wing["r"]))
                for lat_f in lat_opts:
                    for tl in tilt_opts:
                        cand_h = _fit_wing_leaf(h_wing, sh_c, (0.0, sy), len_mm, hw_mm, tl, lat_f * rh_c, bow_f, s_f)
                        cand_v = _fit_wing_leaf(v_wing, sv_c, (1.0, 0.0), len_mm, hw_mm, tl, lat_f * rv_c, bow_f, s_f)
                        if _commit_sym_pair(cand_h, cand_v):
                            mh_ok, mv_ok = cand_h, cand_v
                            end_h = sh_c + 0.42 * len_mm
                            end_v = sv_c + 0.42 * len_mm
                            break
                    if mh_ok is not None:
                        break
                if mh_ok is not None:
                    break
            if mh_ok is None or mv_ok is None:
                break
            wing_pairs.append([mh_ok, mv_ok])
            prev_end_h, prev_end_v = end_h, end_v
            nxt_h = _find_clear_wing_start(h_wing, occ_dil, s_min_mm=max(0.0, end_h - 1.2))
            nxt_v = _find_clear_wing_start(v_wing, occ_dil, s_min_mm=max(0.0, end_v - 1.2))
            if nxt_h is None or nxt_v is None:
                break
            s_cur_h, s_cur_v = float(nxt_h), float(nxt_v)

    # 3) On medium arch spandrels (e.g. 5x7_arch, 6x6_arch), tuck a crisp inner-arch companion laurel pair
    #    hugging the lower-inner side of the corner pocket if >= 2.25mm rib fits cleanly (gives 7-leaf alternating spray!)
    inner_pocket_pair = None
    if len(wing_pairs) >= 1 and 18.0 <= d45 < 29.0 and not sp["is_rect"] and h_wing is not None and v_wing is not None:
        in_len = float(np.clip(0.45 * d45, 7.8, 11.2))
        in_hw = float(np.clip(0.186 * in_len, 1.50, 2.20))
        for s_in in (3.0, 4.5, 6.0, 7.5, 1.5):
            if s_in > float(h_wing["s"][-1]) - 2.0 or s_in > float(v_wing["s"][-1]) - 2.0:
                continue
            rh_in = float(np.interp(s_in, h_wing["s"], h_wing["r"]))
            rv_in = float(np.interp(s_in, v_wing["s"], v_wing["r"]))
            for lat_f in (0.45, 0.36, 0.54):
                cand_h = _fit_wing_leaf(h_wing, s_in, (0.0, sy), in_len, in_hw, 14.0, lat_f * rh_in, -0.10, -0.025)
                cand_v = _fit_wing_leaf(v_wing, s_in, (1.0, 0.0), in_len, in_hw, 14.0, lat_f * rv_in, -0.10, -0.025)
                if _commit_sym_pair(cand_h, cand_v):
                    inner_pocket_pair = [cand_h, cand_v]
                    break
            if inner_pocket_pair is not None:
                break

    if not wing_pairs:
        return []

    full_spray = list(core_leaves)
    for wp in wing_pairs:
        full_spray.extend(wp)
    if inner_pocket_pair is not None:
        full_spray.extend(inner_pocket_pair)

    out = [full_spray]
    if inner_pocket_pair is not None:
        base_spray = list(core_leaves)
        for wp in wing_pairs:
            base_spray.extend(wp)
        out.append(base_spray)
    if len(wing_pairs) > 1:
        out.append(list(core_leaves) + list(wing_pairs[0]))
    return out


def _apply_anti_dot_quality_guard(placed_left, safe_zone, ppm_f, min_area_mm2=12.0, min_width_mm=2.2, max_neighbor_gap_mm=6.0):
    """Filter out micro-slivers, lonely binder-hole dots, and detached stray specks per corner quadrant."""
    H, W = placed_left.shape
    mid_y, mid_x = H // 2, W // 2
    cleaned_left = np.zeros((H, W), dtype=bool)
    total_kept_left = 0

    for y0, y1 in ((0, mid_y), (mid_y, H)):
        q_mask = np.zeros((H, W), dtype=bool)
        q_mask[y0:y1, :mid_x] = placed_left[y0:y1, :mid_x] & safe_zone[y0:y1, :mid_x]
        if not q_mask.any():
            continue
        n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(q_mask.astype(np.uint8), connectivity=8)
        comps = []
        for cid in range(1, n_cc):
            cm = (cc == cid)
            area_mm2, max_w_mm = _mask_area_and_width_mm(cm, ppm_f)
            if area_mm2 < float(min_area_mm2) or max_w_mm < float(min_width_mm):
                continue
            cnts, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim_px = float(cv2.arcLength(cnts[0], True)) if cnts else 0.0
            circ = (4.0 * float(np.pi) * float(stats[cid, cv2.CC_STAT_AREA]) / max(1.0, perim_px * perim_px))
            comps.append({"mask": cm, "area_mm2": area_mm2, "max_w_mm": max_w_mm, "circ": circ})

        if not comps:
            continue

        # Drop isolated satellite specks that float > max_neighbor_gap_mm away from the rest of the corner motif
        if len(comps) >= 2:
            kept_cohesive = []
            for idx_a, ca in enumerate(comps):
                other = np.zeros((H, W), dtype=bool)
                for idx_b, cb in enumerate(comps):
                    if idx_b != idx_a:
                        other |= cb["mask"]
                d_to_other = ndimage.distance_transform_edt(~other) / ppm_f
                min_gap = float(d_to_other[ca["mask"]].min())
                if min_gap <= float(max_neighbor_gap_mm):
                    kept_cohesive.append(ca)
            comps = kept_cohesive

        # Anti-binder-hole gate: never leave a single lonely circular or small dot in a corner quadrant
        if len(comps) == 1 and (comps[0]["area_mm2"] < 30.0 or comps[0]["circ"] > 0.78):
            continue
        if len(comps) == 0:
            continue

        for c in comps:
            cleaned_left |= c["mask"]
            total_kept_left += 1

    return cleaned_left, total_kept_left


def inject_frame_filigree(frame_mask, ppm, style="botanical", pin_centers_mm=None,
                          rim_margin_mm=3.2, min_web_mm=2.2):
    """Carve peel-safe, hairpin-free, strictly mirror-symmetric spandrel filigree into a shadowbox mat frame."""
    st = str(style or "none").strip().lower()
    if not st or st == "none":
        return frame_mask.copy(), {"style": "none", "cutout_count": 0, "carved_area_pct": 0.0, "min_web_mm": min_web_mm}
    if st == "geometric":
        st = "art_deco"

    H, W = frame_mask.shape
    ppm_f = float(ppm)
    eff_web = max(2.0 if st == "botanical" else 2.2, float(min_web_mm))
    safe_zone, ob_px, eff_rim, d_ap_mm = _build_filigree_safe_zone(
        frame_mask, ppm_f, pin_centers_mm=pin_centers_mm, rim_margin_mm=rim_margin_mm,
    )

    k_web = _disk(eff_web * ppm_f)
    placed_left = np.zeros((H, W), dtype=bool)

    for is_top in (True, False):
        sp = _analyze_quadrant_spandrel(safe_zone, d_ap_mm, ob_px, ppm_f, is_top=is_top, eff_web_mm=eff_web)
        if sp is None:
            continue
        if st == "botanical":
            group_options = _generate_botanical_quadrant(H, W, ppm_f, sp, rib_mm=eff_web)
        elif st == "mandala":
            group_options = _generate_mandala_quadrant(H, W, ppm_f, sp, rib_mm=eff_web)
        else:
            group_options = _generate_art_deco_quadrant(H, W, ppm_f, sp, rib_mm=eff_web)

        for grp in group_options:
            trial_left = placed_left.copy()
            ok_grp = True
            for sub_m in grp:
                if sub_m is None or not sub_m.any():
                    ok_grp = False
                    break
                if (sub_m & (~safe_zone)).any():
                    ok_grp = False
                    break
                sub_r = np.fliplr(sub_m)
                if ((cv2.dilate(sub_m.astype(np.uint8), k_web) > 0) & sub_r).any():
                    ok_grp = False
                    break
                if trial_left.any() and ((cv2.dilate(trial_left.astype(np.uint8), k_web) > 0) & sub_m).any():
                    ok_grp = False
                    break
                trial_left |= sub_m
            if ok_grp:
                placed_left = trial_left
                break

    # Apply strict Anti-Dot Quality Guard (>=12mm^2 area, >=2.2mm width, zero lonely dots or stray satellites)
    placed_left, kept_left = _apply_anti_dot_quality_guard(
        placed_left, safe_zone, ppm_f, min_area_mm2=12.0, min_width_mm=2.2, max_neighbor_gap_mm=6.0,
    )
    placed = (placed_left | np.fliplr(placed_left)) & safe_zone
    placed = placed & np.fliplr(placed)

    # Guarantee single-piece outer frame connectivity (never trap a floating inner cardstock ring)
    carved = frame_mask & (~placed)
    if placed.any():
        n_cc_f = cv2.connectedComponents(carved.astype(np.uint8), connectivity=8)[0]
        if n_cc_f > 2:
            carved = _keep_largest_cc(carved)
            placed = frame_mask & (~carved)

    n_final_cutouts = cv2.connectedComponents(placed.astype(np.uint8), connectivity=8)[0] - 1 if placed.any() else 0
    pct = 100.0 * float(placed.sum()) / max(1.0, float(frame_mask.sum()))
    return carved, {
        "style": style,
        "cutout_count": int(n_final_cutouts),
        "carved_area_pct": round(pct, 2),
        "min_web_mm": eff_web,
        "rim_margin_mm": eff_rim,
    }


def _stamp_almond_leaf(canvas, cx, cy, ang_deg, rx_px, ry_px):
    """Draw a sleek, peel-safe botanical laurel/almond leaf with smooth curved tips (0 hairpins, 0 faceting)."""
    a_rad = float(np.radians(ang_deg))
    ca, sa = float(np.cos(a_rad)), float(np.sin(a_rad))
    ts = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False, dtype=np.float32)
    # Smooth tapered botanical contour with generous tip radius so 5 ppm vectorization stays curved (not hexagonal)
    lx = rx_px * np.cos(ts)
    ly = ry_px * np.sin(ts) * (0.85 + 0.15 * (np.sin(ts) ** 2))
    px = lx * ca - ly * sa + float(cx)
    py = lx * sa + ly * ca + float(cy)
    pts = np.round(np.column_stack([px, py])).astype(np.int32)
    cv2.fillPoly(canvas, [pts], 1)


def _stamp_interior_motif(canvas, cx, cy, ang_deg, ppm, style, flip_x=False):
    """Stamp a crisp, peel-safe (>=52 deg corners), museum-grade architectural/botanical/mandala relief cutout."""
    st = str(style or "botanical").lower()
    a_rad = float(np.radians(ang_deg))
    if st == "mandala":
        # Crisp architectural scalloped lotus quatrefoil (elongated along tangent so it fits slim upper-arch crowns!)
        r_c = max(3, int(round(1.65 * ppm)))
        d_tan = max(3, int(round(1.95 * ppm)))
        d_nrm = max(2, int(round(0.95 * ppm)))
        r_tan = max(3, int(round(1.38 * ppm)))
        r_nrm = max(2, int(round(1.20 * ppm)))
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r_c, 1, -1)
        for delta, dist_l, rad_l in ((0.0, d_tan, r_tan), (180.0, d_tan, r_tan), (90.0, d_nrm, r_nrm), (270.0, d_nrm, r_nrm)):
            r_a = float(np.radians(ang_deg + delta))
            cv2.circle(
                canvas,
                (int(round(cx + dist_l * np.cos(r_a))), int(round(cy + dist_l * np.sin(r_a)))),
                rad_l, 1, -1,
            )
    elif st == "art_deco":
        # Crisp faceted convex 4-point Gatsby Deco diamond (interior angles ~52/128 deg, zero <35 deg hairpins)
        rx_d = max(5.5, 4.15 * float(ppm))
        ry_d = max(3.5, 2.05 * float(ppm))
        ca, sa = float(np.cos(a_rad)), float(np.sin(a_rad))
        local = np.array([[rx_d, 0.0], [0.0, ry_d], [-rx_d, 0.0], [0.0, -ry_d]], dtype=np.float32)
        rot = np.column_stack([local[:, 0] * ca - local[:, 1] * sa + cx, local[:, 0] * sa + local[:, 1] * ca + cy])
        cv2.fillConvexPoly(canvas, np.round(rot).astype(np.int32), 1)
    else:
        # Sleek arched botanical laurel leaf aligned tangentially along the frame contour
        _stamp_almond_leaf(canvas, cx, cy, ang_deg, max(6.0, 4.35 * float(ppm)), max(3.0, 1.65 * float(ppm)))


def _stamp_interior_motif_compact(canvas, cx, cy, ang_deg, ppm, style, flip_x=False):
    """Graceful compact scale (>=12 mm^2, zero <10 mm^2 stray specks) keeping botanical/mandala/art_deco distinct."""
    st = str(style or "botanical").lower()
    a_rad = float(np.radians(ang_deg))
    if st == "mandala":
        r_c = max(3, int(round(1.42 * ppm)))
        d_tan = max(3, int(round(1.62 * ppm)))
        d_nrm = max(2, int(round(0.82 * ppm)))
        r_tan = max(3, int(round(1.20 * ppm)))
        r_nrm = max(2, int(round(1.06 * ppm)))
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r_c, 1, -1)
        for delta, dist_l, rad_l in ((0.0, d_tan, r_tan), (180.0, d_tan, r_tan), (90.0, d_nrm, r_nrm), (270.0, d_nrm, r_nrm)):
            r_a = float(np.radians(ang_deg + delta))
            cv2.circle(
                canvas,
                (int(round(cx + dist_l * np.cos(r_a))), int(round(cy + dist_l * np.sin(r_a)))),
                rad_l, 1, -1,
            )
    elif st == "art_deco":
        rx_d = max(4.5, 3.30 * float(ppm))
        ry_d = max(3.0, 1.68 * float(ppm))
        ca, sa = float(np.cos(a_rad)), float(np.sin(a_rad))
        local = np.array([[rx_d, 0.0], [0.0, ry_d], [-rx_d, 0.0], [0.0, -ry_d]], dtype=np.float32)
        rot = np.column_stack([local[:, 0] * ca - local[:, 1] * sa + cx, local[:, 0] * sa + local[:, 1] * ca + cy])
        cv2.fillConvexPoly(canvas, np.round(rot).astype(np.int32), 1)
    else:
        _stamp_almond_leaf(canvas, cx, cy, ang_deg, max(5.0, 3.45 * float(ppm)), max(2.5, 1.35 * float(ppm)))


def _build_exact_aperture_window(
    H, W, pad_px, ppm, frame_shape, text_boxes=None, expand_mm=0.0, n_bevel_steps=2, text_margin_mm=5.5
):
    """Delegate directly to custom_frames_v2.build_frame_aperture_window (single source of truth for MatFrame)."""
    return build_frame_aperture_window(
        H, W, int(pad_px), float(ppm), shape=frame_shape,
        n_bevel_steps=int(n_bevel_steps), bevel_step_mm=2.2,
        expand_offset_mm=float(expand_mm), text_boxes=text_boxes,
        text_margin_mm=text_margin_mm,
    )


def _stamp_pill_slot(canvas, cx, cy, ang_deg, rx_px, ry_px):
    """Draw a rounded pill-shaped geometric sunburst slot with zero acute blade corners."""
    a_rad = float(np.radians(ang_deg))
    ca, sa = float(np.cos(a_rad)), float(np.sin(a_rad))
    rad = max(2, int(round(ry_px)))
    half_len = max(0.0, float(rx_px) - float(rad))
    p1 = (int(round(cx - half_len * ca)), int(round(cy - half_len * sa)))
    p2 = (int(round(cx + half_len * ca)), int(round(cy + half_len * sa)))
    cv2.line(canvas, p1, p2, 1, thickness=max(3, 2 * rad))
    cv2.circle(canvas, p1, rad, 1, -1)
    cv2.circle(canvas, p2, rad, 1, -1)


def _keep_main_crown_cc(mask_bool):
    """Keep only the primary connected crown component so tapered ends never leave stray pebbles."""
    n_cc, cc, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return mask_bool
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return cc == best


def _build_tapered_crown_filigree(ap_raw, ap_dist_mm, ppm, style, text_excl_sym, max_theta_deg=40.0):
    """Build a slim, mirror-symmetric, gracefully tapered upper-arch crown filigree strictly inside ap_raw."""
    H, W = ap_raw.shape
    ys_ap, xs_ap = np.where(ap_raw)
    if len(ys_ap) < 200:
        return None
    ap_top, ap_bot = int(ys_ap.min()), int(ys_ap.max())
    ap_left, ap_right = int(xs_ap.min()), int(xs_ap.max())
    ap_w = max(1, ap_right - ap_left + 1)
    ap_h = max(1, ap_bot - ap_top + 1)
    ap_cx = 0.5 * (W - 1)
    ppm_f = max(float(ppm), 1e-6)
    scale = float(np.clip(min(ap_w, ap_h) / (155.0 * ppm_f), 0.78, 0.88))

    yy, xx = np.mgrid[0:H, 0:W]
    cy_ref = float(ap_top) + 0.44 * float(ap_h)
    rx_ref = max(10.0, 0.5 * float(ap_w))
    ry_ref = max(10.0, 0.44 * float(ap_h))
    nx = (xx.astype(np.float32) - float(ap_cx)) / rx_ref
    ny = (yy.astype(np.float32) - cy_ref) / ry_ref
    # Signed polar angle from top apex (0 deg), symmetric left/right
    theta_deg = np.degrees(np.arctan2(-nx, -ny))
    abs_theta = np.abs(theta_deg)

    ap_gx = cv2.Sobel(ap_dist_mm, cv2.CV_32F, 1, 0, ksize=5)
    ap_gy = cv2.Sobel(ap_dist_mm, cv2.CV_32F, 0, 1, ksize=5)

    t_span = float(np.clip(max_theta_deg, 28.0, 42.0))
    rim_pts_m = ap_raw & (ap_dist_mm <= 1.25) & (abs_theta <= 78.0) & (yy <= ap_top + int(0.42 * ap_h))
    ry_pts, rx_pts = np.where(rim_pts_m)
    if len(ry_pts) < 20:
        return None
    r_thetas = theta_deg[ry_pts, rx_pts]

    def _rim_frame(t_deg):
        idx = int(np.argmin(np.abs(r_thetas - float(t_deg))))
        px, py = float(rx_pts[idx]), float(ry_pts[idx])
        gx_v, gy_v = float(ap_gx[int(py), int(px)]), float(ap_gy[int(py), int(px)])
        gn = float(np.hypot(gx_v, gy_v))
        if gn > 1e-5:
            in_x, in_y = gx_v / gn, gy_v / gn
        else:
            vx, vy = float(ap_cx) - px, cy_ref - py
            vn = max(1e-5, float(np.hypot(vx, vy)))
            in_x, in_y = vx / vn, vy / vn
        tan_x, tan_y = -in_y, in_x
        ang_tan = float(np.degrees(np.arctan2(tan_y, tan_x)))
        return px, py, in_x, in_y, tan_x, tan_y, ang_tan

    u = np.clip(abs_theta / max(1.0, t_span), 0.0, 1.0)
    cos_u = np.maximum(0.0, np.cos(0.5 * np.pi * u))
    in_crown = ap_raw & (abs_theta <= t_span) & (yy <= ap_top + int(0.27 * ap_h))

    st = str(style or "botanical").strip().lower()
    pos_u8 = np.zeros((H, W), dtype=np.uint8)
    void_specs = []
    outer_eyelets = []

    if st == "mandala":
        # Smooth, continuous lotus-ogee arch molding tapering gracefully into the inner rim (zero cramped bumps)
        d_base = 1.6 * scale + 3.0 * scale * (cos_u ** 1.25)
        pos_u8[in_crown & (ap_dist_mm <= d_base)] = 1
        pos = (pos_u8 > 0) & ap_raw & (yy <= ap_top + int(0.28 * ap_h))
        pos = cv2.morphologyEx(pos.astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.72 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        pos = cv2.morphologyEx(pos.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.90 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

        # Graduated 5-pearl tiara eyelets inside safe lotus lace webs
        for f_v, d_v, r_v in (
            (0.00, 3.6 * scale, 1.25 * scale),
            (0.22, 3.1 * scale, 1.15 * scale),
            (0.45, 2.4 * scale, 0.98 * scale),
        ):
            angles = (0.0,) if f_v == 0.0 else (f_v * t_span, -f_v * t_span)
            for ta in angles:
                px, py, in_x, in_y, _, _, _ = _rim_frame(ta)
                vm = np.zeros((H, W), dtype=np.uint8)
                cv2.circle(
                    vm,
                    (int(round(px + d_v * ppm_f * in_x)), int(round(py + d_v * ppm_f * in_y))),
                    max(2, int(round(r_v * ppm_f))),
                    1,
                    -1,
                )
                void_specs.append(vm > 0)
        for f_e, d_e, r_e in ((0.00, 9.6 * scale, 1.15 * scale), (0.22, 8.5 * scale, 0.98 * scale)):
            angles = (0.0,) if f_e == 0.0 else (f_e * t_span, -f_e * t_span)
            for ta in angles:
                px, py, in_x, in_y, _, _, _ = _rim_frame(ta)
                em = np.zeros((H, W), dtype=np.uint8)
                cv2.circle(
                    em,
                    (int(round(px + d_e * ppm_f * in_x)), int(round(py + d_e * ppm_f * in_y))),
                    max(2, int(round(r_e * ppm_f))),
                    1,
                    -1,
                )
                outer_eyelets.append(em > 0)

    elif st == "art_deco":
        # Sleek 3-tier Gatsby stepped sunburst crown hugging the upper arch contour cleanly
        px0, py0, in_x0, in_y0, _, _, _ = _rim_frame(0.0)
        tier0 = in_crown & (ap_dist_mm <= (2.0 * scale + 0.8 * scale * cos_u))
        tier1 = in_crown & (u <= 0.72) & (ap_dist_mm <= 3.9 * scale)
        tier2 = in_crown & (u <= 0.44) & (ap_dist_mm <= 5.9 * scale)
        tier3 = in_crown & (u <= 0.20) & (ap_dist_mm <= 7.8 * scale)
        keystone = in_crown & (u <= 0.14) & (ap_dist_mm <= (8.5 * scale - 8.0 * scale * u))
        pos = (tier0 | tier1 | tier2 | tier3 | keystone) & ap_raw
        pos = cv2.morphologyEx(pos.astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.60 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        pos = cv2.morphologyEx(pos.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.90 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

        # Central faceted 4-point Gatsby diamond (~56/124 deg angles -> 0 blade hairpins) + angled sunburst pills
        vm_d = np.zeros((H, W), dtype=np.uint8)
        cx_d = px0 + 4.1 * scale * ppm_f * in_x0
        cy_d = py0 + 4.1 * scale * ppm_f * in_y0
        rx_d, ry_d = max(4.5, 3.0 * scale * ppm_f), max(2.6, 1.55 * scale * ppm_f)
        loc = np.array([[rx_d, 0.0], [0.0, ry_d], [-rx_d, 0.0], [0.0, -ry_d]], dtype=np.float32)
        rot = np.column_stack([loc[:, 0] + cx_d, loc[:, 1] + cy_d])
        cv2.fillConvexPoly(vm_d, np.round(rot).astype(np.int32), 1)
        void_specs.append(vm_d > 0)

        for sign_s in (-1.0, 1.0):
            px_s, py_s, in_xs, in_ys, _, _, ang_ts = _rim_frame(sign_s * 0.34 * t_span)
            vm_s = np.zeros((H, W), dtype=np.uint8)
            _stamp_pill_slot(
                vm_s,
                px_s + 2.9 * scale * ppm_f * in_xs,
                py_s + 2.9 * scale * ppm_f * in_ys,
                ang_ts + sign_s * 10.0,
                max(3.4, 2.2 * scale * ppm_f),
                max(1.9, 0.90 * scale * ppm_f),
            )
            void_specs.append(vm_s > 0)
        em_d = np.zeros((H, W), dtype=np.uint8)
        cx_e, cy_e = px0 + 10.6 * scale * ppm_f * in_x0, py0 + 10.6 * scale * ppm_f * in_y0
        loc_e = np.array(
            [[2.6 * scale * ppm_f, 0.0], [0.0, 1.4 * scale * ppm_f], [-2.6 * scale * ppm_f, 0.0], [0.0, -1.4 * scale * ppm_f]],
            dtype=np.float32,
        )
        cv2.fillConvexPoly(em_d, np.round(np.column_stack([loc_e[:, 0] + cx_e, loc_e[:, 1] + cy_e])).astype(np.int32), 1)
        outer_eyelets.append(em_d > 0)

    else:
        # Botanical sweeping laurel-tendril crown with sculpted leaf finials tapering cleanly into the rim
        d_env = 2.0 * scale + 4.8 * scale * (cos_u ** 1.40)
        pos_u8[in_crown & (ap_dist_mm <= d_env)] = 1
        for f_t, d_f, ax_f, ay_f, tilt in (
            (0.00, 5.8 * scale, 3.6 * scale, 1.85 * scale, 0.0),
            (0.29, 4.9 * scale, 3.1 * scale, 1.55 * scale, 15.0),
            (0.56, 3.2 * scale, 2.5 * scale, 1.28 * scale, 20.0),
        ):
            angles = [(0.0, tilt)] if f_t == 0.0 else [(f_t * t_span, tilt), (-f_t * t_span, -tilt)]
            for ta, tl in angles:
                px, py, in_x, in_y, _, _, ang_t = _rim_frame(ta)
                _stamp_almond_leaf(
                    pos_u8,
                    px + d_f * ppm_f * in_x,
                    py + d_f * ppm_f * in_y,
                    ang_t + tl,
                    max(4.0, ax_f * ppm_f),
                    max(2.3, ay_f * ppm_f),
                )
        pos = (pos_u8 > 0) & ap_raw & (yy <= ap_top + int(0.28 * ap_h))
        pos = cv2.morphologyEx(pos.astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.90 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        pos = cv2.morphologyEx(pos.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.90 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

        # Pierced botanical laurel almond-leaf cutouts following the sweeping crown arc
        for f_v, d_v, ax_v, ay_v, tilt in (
            (0.00, 3.6 * scale, 3.4 * scale, 1.22 * scale, 0.0),
            (0.34, 2.9 * scale, 2.5 * scale, 1.00 * scale, 15.0),
        ):
            angles = [(0.0, tilt)] if f_v == 0.0 else [(f_v * t_span, tilt), (-f_v * t_span, -tilt)]
            for ta, tl in angles:
                px, py, in_x, in_y, _, _, ang_t = _rim_frame(ta)
                vm = np.zeros((H, W), dtype=np.uint8)
                _stamp_almond_leaf(
                    vm,
                    px + d_v * ppm_f * in_x,
                    py + d_v * ppm_f * in_y,
                    ang_t + tl,
                    max(3.5, ax_v * ppm_f),
                    max(1.9, ay_v * ppm_f),
                )
                void_specs.append(vm > 0)
        for ta, tl in ((0.22 * t_span, 20.0), (-0.22 * t_span, -20.0)):
            px, py, in_x, in_y, _, _, ang_t = _rim_frame(ta)
            em = np.zeros((H, W), dtype=np.uint8)
            _stamp_almond_leaf(
                em,
                px + 8.8 * scale * ppm_f * in_x,
                py + 8.8 * scale * ppm_f * in_y,
                ang_t + tl,
                max(3.6, 2.5 * scale * ppm_f),
                max(1.9, 1.1 * scale * ppm_f),
            )
            outer_eyelets.append(em > 0)

    # Mirror strictly left-right and keep single unified crown body inside ap_raw
    sym_pos = _keep_main_crown_cc((pos | np.fliplr(pos)) & ap_raw & (~text_excl_sym))
    sym_pos = (sym_pos | np.fliplr(sym_pos)) & ap_raw & (~text_excl_sym)

    # Filter pierced voids strictly inside safe interior of sym_pos (>= 1.48 mm webs -> peel-safe @10/20/40)
    safe_void_zone = cv2.erode(
        sym_pos.astype(np.uint8),
        _disk(1.48 * ppm_f),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=0,
    ) > 0
    k_vweb = _disk(1.55 * ppm_f)
    min_void_px = max(14, int(round(2.3 * ppm_f * ppm_f)))
    sym_voids = np.zeros((H, W), dtype=bool)
    for vm in void_specs:
        vm_sym = vm | np.fliplr(vm)
        v_ok = vm_sym & safe_void_zone
        if int(v_ok.sum()) < min_void_px:
            continue
        if float(v_ok.sum()) / float(max(1, int(vm_sym.sum()))) < 0.78:
            continue
        if sym_voids.any() and ((cv2.dilate(sym_voids.astype(np.uint8), k_vweb) > 0) & v_ok).any():
            continue
        sym_voids |= v_ok

    sym_voids = (sym_voids | np.fliplr(sym_voids)) & sym_pos
    sym_net = sym_pos & (~sym_voids)
    if int(sym_net.sum()) < 250:
        return None
    ys_b = np.where(sym_pos)[0]
    return {
        "pos": sym_pos,
        "voids": sym_voids,
        "net": sym_net,
        "outer_eyelets": outer_eyelets,
        "abs_theta": abs_theta,
        "ap_top": ap_top,
        "ap_bot": ap_bot,
        "ap_h": ap_h,
        "crown_bot": int(ys_b.max()) if len(ys_b) else ap_top,
        "t_span": t_span,
        "scale": scale,
    }


def _rgb_to_lab(rgb_3):
    """Convert an RGB 3-tuple (0..255) to CIE L*a*b* floats."""
    arr = np.uint8([[[int(np.clip(rgb_3[0], 0, 255)), int(np.clip(rgb_3[1], 0, 255)), int(np.clip(rgb_3[2], 0, 255))]]])
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    return np.array([lab[0] * (100.0 / 255.0), lab[1] - 128.0, lab[2] - 128.0], dtype=np.float32)


def _hex_to_lab(hex_str):
    """Convert a #RRGGBB hex string to CIE L*a*b* floats, or None if invalid."""
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) != 6:
        return None
    try:
        return _rgb_to_lab((int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)))
    except ValueError:
        return None


def _layers_color_harmonious(lab_fg, lab_bg, max_de=30.0, max_dl=20.0):
    """Return True only when fg/bg form a subtle tone-on-tone pair (never bright yellow/gold over dark night sky)."""
    if lab_fg is None or lab_bg is None:
        return False
    de = float(np.linalg.norm(lab_fg - lab_bg))
    dl = abs(float(lab_fg[0]) - float(lab_bg[0]))
    if de > max_de or dl > max_dl:
        return False
    # Explicitly forbid bright or warm-yellow overlays onto dark cool night sky
    if float(lab_fg[0]) > 58.0 and float(lab_bg[0]) < 38.0:
        return False
    if float(lab_fg[2]) > 20.0 and float(lab_bg[2]) < 0.0:
        return False
    return True


def _is_foam_cantilever_safe(
    cand_mask: np.ndarray,
    below_mask: np.ndarray,
    ppm: float,
    max_dots: int = 20,
    max_geo_limit_mm: float = 45.0,
) -> bool:
    """Verify candidate sheet retains full foam-tape cantilever stability without downgrading to FLAT_GLUE."""
    m_i = cand_mask.astype(bool)
    ov = m_i & below_mask.astype(bool)
    if not m_i.any() or not ov.any():
        return False
    H, W = m_i.shape
    ppm_f = max(float(ppm), 1e-6)
    edt_ov_mm = np.maximum(
        0.0,
        ndimage.distance_transform_edt(np.pad(ov, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
    ) / ppm_f

    ds = 4
    h_ds, w_ds = max(32, H // ds), max(32, W // ds)
    ppm_ds = 0.5 * ppm_f * (float(w_ds) / float(max(1, W)) + float(h_ds) / float(max(1, H)))
    m_ds = cv2.resize(m_i.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.15
    if not m_ds.any():
        return False

    # Simulate perimeter strips along Top/Bottom/Left/Right (matching assembly_guide_v2 thresholds)
    margin_mm = 0.95
    strip_w_mm = 2.5
    min_len_px = int(round(20.0 * ppm_f))
    bm = max(2, min(int(round(12.0 * ppm_f)), int(round(min(H, W) * 0.38))))
    safe_strip = edt_ov_mm >= (margin_mm + 0.5 * strip_w_mm + 0.12)
    if not safe_strip.any():
        safe_strip = edt_ov_mm >= (margin_mm + 0.5 * strip_w_mm - 0.10)

    strip_mask = np.zeros((H, W), dtype=bool)
    perim_sides = 0
    w_spx = max(1, int(np.floor(strip_w_mm * ppm_f)))
    half_w = max(1, w_spx // 2)
    band_specs = (
        (safe_strip[:bm, :], True, 0, 0),
        (safe_strip[H - bm:, :], True, 0, H - bm),
        (safe_strip[:, :bm], False, 0, 0),
        (safe_strip[:, W - bm:], False, W - bm, 0),
    )
    for bmask, horiz, ox, oy in band_specs:
        if not bmask.any():
            continue
        arr = bmask if horiz else bmask.T
        best_l, best_line, best_s, best_e = 0, -1, 0, 0
        for idx in range(arr.shape[0]):
            row = arr[idx]
            if int(row.sum()) < max(min_len_px, best_l + 1):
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
            j = int(np.argmax(lens))
            if int(lens[j]) > best_l and int(lens[j]) >= min_len_px:
                best_l = int(lens[j])
                best_line = idx
                best_s = int(starts[j])
                best_e = int(ends[j]) - 1
        if best_line >= 0:
            perim_sides += 1
            if horiz:
                y0 = max(0, oy + best_line - half_w)
                y1 = min(H, oy + best_line + half_w + 1)
                strip_mask[y0:y1, ox + best_s:ox + best_e + 1] = True
            else:
                x0 = max(0, ox + best_line - half_w)
                x1 = min(W, ox + best_line + half_w + 1)
                strip_mask[oy + best_s:oy + best_e + 1, x0:x1] = True

    foam_mask = strip_mask & ov
    strip_ds = cv2.resize(foam_mask.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.25
    ys_s, xs_s = np.where(strip_ds)
    seeds = list(zip(ys_s.tolist(), xs_s.tolist()))

    # Simulate greedy farthest-first 1.6mm micro-dot placement (matching assembly_guide_v2 max_dots=20)
    dot_d_mm = 1.6
    safe_dot = edt_ov_mm >= (margin_mm + 0.5 * dot_d_mm + 0.12)
    safe_dot_ds = cv2.resize(safe_dot.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.85
    min_dot_sep_ds = max(2, int(round(8.0 * ppm_ds)))
    occ = ndimage.binary_dilation(strip_ds, iterations=min_dot_sep_ds // 2) if seeds else np.zeros((h_ds, w_ds), dtype=bool)
    r_dot_px = max(1, int(np.floor(0.5 * dot_d_mm * ppm_f)))

    if not seeds and safe_dot.any():
        cy0, cx0 = divmod(int(np.argmax(np.where(safe_dot, edt_ov_mm, -1.0))), W)
        sx0 = min(w_ds - 1, max(0, int(round((cx0 + 0.5) * w_ds / float(W) - 0.5))))
        sy0 = min(h_ds - 1, max(0, int(round((cy0 + 0.5) * h_ds / float(H) - 0.5))))
        seeds.append((sy0, sx0))
        cv2.circle(foam_mask.view(np.uint8), (cx0, cy0), r_dot_px, 1, -1)
        occ[max(0, sy0 - min_dot_sep_ds):sy0 + min_dot_sep_ds + 1,
            max(0, sx0 - min_dot_sep_ds):sx0 + min_dot_sep_ds + 1] = True

    n_dots = 0
    for _ in range(int(max_dots)):
        if not seeds:
            break
        gdist = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
        fin = m_ds & np.isfinite(gdist)
        if np.any(fin) and float(gdist[fin].max()) <= 28.0:
            break
        cand = safe_dot_ds & np.isfinite(gdist) & (~occ)
        if not np.any(cand):
            break
        vals = np.where(cand, gdist, -1.0)
        sy, sx = divmod(int(np.argmax(vals)), w_ds)
        if float(vals[sy, sx]) <= 14.0:
            break
        seeds.append((sy, sx))
        n_dots += 1
        cx = max(0, min(W - 1, int(round((sx + 0.5) * float(W) / float(w_ds) - 0.5))))
        cy = max(0, min(H - 1, int(round((sy + 0.5) * float(H) / float(h_ds) - 0.5))))
        cv2.circle(foam_mask.view(np.uint8), (cx, cy), r_dot_px, 1, -1)
        occ[max(0, sy - min_dot_sep_ds):sy + min_dot_sep_ds + 1,
            max(0, sx - min_dot_sep_ds):sx + min_dot_sep_ds + 1] = True

    if not seeds or not foam_mask.any():
        return False
    gdist_f = _geodesic_bfs_dist_mm(m_ds, seeds, ppm_ds)
    fin_f = m_ds & np.isfinite(gdist_f)
    if not np.any(fin_f):
        return False
    unreach_frac = float(int((m_ds & (~np.isfinite(gdist_f))).sum())) / max(1.0, float(int(m_ds.sum())))
    if unreach_frac > 0.05:
        return False
    max_geo = float(gdist_f[fin_f].max())
    if max_geo <= float(max_geo_limit_mm):
        return True
    if perim_sides >= 3:
        edt_to_foam_mm = ndimage.distance_transform_edt(~foam_mask) / ppm_f
        euclid_max_mm = float(edt_to_foam_mm[m_i].max())
        edt_ds_mm = cv2.resize(edt_to_foam_mm.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA)
        max_tort_excess = float((gdist_f[fin_f] - np.maximum(52.0, 1.8 * edt_ds_mm[fin_f] + 6.0)).max())
        if max_tort_excess <= -0.5 and euclid_max_mm <= 43.0:
            return True
    return False


def _recessed_lace_color_score(lab_below, lab_layer):
    """Score harmonious recessed openwork piercing revealing lab_below through lab_layer (None = forbidden)."""
    if lab_below is None or lab_layer is None:
        return 0.5
    de = float(np.linalg.norm(lab_below - lab_layer))
    if de < 6.5:
        return None
    L_b, a_b, b_b = float(lab_below[0]), float(lab_below[1]), float(lab_below[2])
    L_l, a_l, b_l = float(lab_layer[0]), float(lab_layer[1]), float(lab_layer[2])
    # Never reveal harsh green foliage through a cool dark night sky
    if a_b < -8.0 and a_l > -4.0 and L_l < 40.0:
        return None
    # Allow ONLY refined tone-on-tone / cool-on-cool / warm-on-warm recessed pairs (never yellow dots in dark skies/clouds!)
    if not _layers_color_harmonious(lab_below, lab_layer, max_de=34.0, max_dl=26.0):
        return None
    if b_b > 16.0 and b_l < 0.0:
        return None
    if a_b > 12.0 and b_b > 12.0 and b_l <= 2.0:
        return None
    hue_dist = float(np.hypot(a_b - a_l, b_b - b_l))
    contrast = min(1.0, de / 34.0)
    harmony = max(0.0, 1.0 - hue_dist / 36.0)
    return float(0.65 * contrast + 0.55 * harmony)


def _trim_color_score(lab_fg, lab_bg):
    """Score harmonious inner-bevel filigree lab_fg against sky lab_bg (forbids grey valances & dark-on-dark mud)."""
    if lab_fg is None:
        return 0.0
    L_fg, a_fg, b_fg = float(lab_fg[0]), float(lab_fg[1]), float(lab_fg[2])
    chroma_fg = float(np.hypot(a_fg, b_fg))
    if lab_bg is not None:
        L_bg, a_bg, b_bg = float(lab_bg[0]), float(lab_bg[1]), float(lab_bg[2])
        de = float(np.linalg.norm(lab_fg - lab_bg))
        if de < 8.0:
            return None
        # Deep dark night sky (e.g. Midnight Navy L* < 24): forbid muddy dark-on-dark smudges
        # AND neutral/cool mid-greys (#6F7882, #929BA3, chroma < 14 in L* [32, 68]);
        # strongly prefer warm archival Cream Parchment / Ivory matching the mat frame,
        # with saturated cool blue/indigo only as secondary fallback!
        if L_bg < 24.0:
            if abs(L_fg - L_bg) < 18.0:
                return None
            if 32.0 <= L_fg <= 68.0 and chroma_fg < 14.0:
                return None
            if L_fg >= 78.0 and abs(a_fg) <= 8.0 and -2.0 <= b_fg <= 22.0:
                return float(3.2 + 0.4 * min(1.0, (L_fg - 78.0) / 22.0))
            if b_bg < -6.0 and 42.0 <= L_fg <= 68.0 and b_fg <= -14.0 and chroma_fg >= 14.0 and abs(L_fg - L_bg) >= 22.0:
                return float(2.4 + 0.25 * max(0.0, 1.0 - abs(L_fg - 52.0) / 20.0))
            return None
        if abs(L_fg - L_bg) < 12.0:
            return None
    # Light/mid sky: forbid pale blobs, saturated warm awnings, and mid/light neutral greys (#6F7882, #AEB5BC, #929BA3)
    if L_fg > 72.0:
        return None
    if L_fg > 48.0 and chroma_fg > 18.0:
        return None
    if L_fg > 42.0 and chroma_fg < 14.0:
        return None
    if lab_bg is not None:
        L_bg, a_bg, b_bg = float(lab_bg[0]), float(lab_bg[1]), float(lab_bg[2])
        # Never graft bright/mid green foliage onto a non-green sky
        if a_fg < -6.0 and L_fg > 32.0 and a_bg > -4.0:
            return None
        # Never graft muddy mid-brown onto a cool dark sky
        if a_fg > 4.5 and b_fg > 5.0 and L_fg > 32.0 and b_bg <= 2.0 and L_bg < 48.0:
            return None
        # Never graft warm yellow/gold onto a cool dark sky
        if b_fg > 16.0 and L_fg > 44.0 and b_bg < 2.0:
            return None
        hue_dist = float(np.hypot(a_fg - a_bg, b_fg - b_bg))
    else:
        hue_dist = chroma_fg
    # Strongly prioritize refined tone-on-tone deep architectural liner tones (L* ~ 14..34: Charcoal Slate,
    # Deep Forest, Espresso) over stark pitch-black smudges (L* < 14) on mid-light skies!
    if lab_bg is not None and float(lab_bg[0]) >= 40.0 and L_fg < 14.0:
        dark_arch = 0.75
    else:
        dark_arch = 2.4 * max(0.0, (42.0 - L_fg) / 42.0)
    hue_harmony = max(0.0, 1.0 - hue_dist / 45.0)
    return float(dark_arch + 0.95 * hue_harmony)


def _lace_continuity_stats(placed, abs_theta, W):
    """Return (n_cutouts, n_left, n_right, left_max_th, right_max_th) for anti-pareidolia continuity gating."""
    if placed is None or not placed.any():
        return 0, 0, 0, 0.0, 0.0
    n_cc, cc, stats, cent = cv2.connectedComponentsWithStats(placed.astype(np.uint8), connectivity=8)
    n_cutouts = 0
    n_left = 0
    n_right = 0
    cx_mid = 0.5 * float(W - 1)
    for ci in range(1, n_cc):
        if int(stats[ci, cv2.CC_STAT_AREA]) < 16:
            continue
        n_cutouts += 1
        cx_c = float(cent[ci][0])
        if cx_c < cx_mid - 2.0:
            n_left += 1
        elif cx_c > cx_mid + 2.0:
            n_right += 1
    l_mask = placed & (np.arange(W)[None, :] < (W // 2))
    r_mask = placed & (np.arange(W)[None, :] >= (W - W // 2))
    l_max = float(abs_theta[l_mask].max()) if l_mask.any() else 0.0
    r_max = float(abs_theta[r_mask].max()) if r_mask.any() else 0.0
    return n_cutouts, n_left, n_right, l_max, r_max


def _build_recessed_lace_cutouts(
    ap_raw,
    ap_dist_mm,
    ppm,
    style,
    safe_pierce,
    max_theta_deg=64.0,
    mirror_motifs=True,
    target_px=1100,
    min_web_mm=1.74,
):
    """Build delicate, continuous arc-length-spaced openwork rim garlands strictly inside safe_pierce."""
    H, W = ap_raw.shape
    ys_ap, xs_ap = np.where(ap_raw)
    if len(ys_ap) < 200 or not safe_pierce.any():
        return None
    ap_top, ap_bot = int(ys_ap.min()), int(ys_ap.max())
    ap_left, ap_right = int(xs_ap.min()), int(xs_ap.max())
    ap_w = max(1, ap_right - ap_left + 1)
    ap_h = max(1, ap_bot - ap_top + 1)
    ap_cx = 0.5 * (W - 1)
    ppm_f = max(float(ppm), 1e-6)
    base_scale = float(np.clip(min(ap_w, ap_h) / (132.0 * ppm_f), 0.78, 1.04))

    yy, xx = np.mgrid[0:H, 0:W]
    cy_ref = float(ap_top) + 0.44 * float(ap_h)
    rx_ref = max(10.0, 0.5 * float(ap_w))
    ry_ref = max(10.0, 0.44 * float(ap_h))
    nx = (xx.astype(np.float32) - float(ap_cx)) / rx_ref
    ny = (yy.astype(np.float32) - cy_ref) / ry_ref
    theta_deg = np.degrees(np.arctan2(-nx, -ny))
    abs_theta = np.abs(theta_deg)

    # Smooth the aperture distance field lightly so scalloped cusp ripples never wobble motif normals
    ap_dist_sm = cv2.GaussianBlur(ap_dist_mm.astype(np.float32), (0, 0), sigmaX=max(1.5, 1.8 * ppm_f))
    ap_gx = cv2.Sobel(ap_dist_sm, cv2.CV_32F, 1, 0, ksize=5)
    ap_gy = cv2.Sobel(ap_dist_sm, cv2.CV_32F, 0, 1, ksize=5)
    rim_pts_m = ap_raw & (ap_dist_mm <= 1.25) & (abs_theta <= 84.0) & (yy <= ap_top + int(0.55 * ap_h))
    ry_pts, rx_pts = np.where(rim_pts_m)
    if len(ry_pts) < 20:
        return None
    r_thetas = theta_deg[ry_pts, rx_pts]

    def _rim_frame(t_deg):
        idx = int(np.argmin(np.abs(r_thetas - float(t_deg))))
        px, py = float(rx_pts[idx]), float(ry_pts[idx])
        gx_v, gy_v = float(ap_gx[int(py), int(px)]), float(ap_gy[int(py), int(px)])
        gn = float(np.hypot(gx_v, gy_v))
        if gn > 1e-5:
            in_x, in_y = gx_v / gn, gy_v / gn
        else:
            vx, vy = float(ap_cx) - px, cy_ref - py
            vn = max(1e-5, float(np.hypot(vx, vy)))
            in_x, in_y = vx / vn, vy / vn
        tan_x, tan_y = -in_y, in_x
        ang_tan = float(np.degrees(np.arctan2(tan_y, tan_x)))
        return px, py, in_x, in_y, tan_x, tan_y, ang_tan

    # Sample the upper-left rim polyline densely (0°..t_span) by true cumulative arc length in mm
    t_span = float(np.clip(max_theta_deg, 32.0, 66.0))
    t_grid = np.linspace(0.0, t_span, int(round(t_span * 2.0)) + 1, dtype=np.float32)
    frames_grid = [_rim_frame(float(tg)) for tg in t_grid]
    arc_mm = np.zeros(len(t_grid), dtype=np.float32)
    for idx_g in range(1, len(t_grid)):
        dx_g = frames_grid[idx_g][0] - frames_grid[idx_g - 1][0]
        dy_g = frames_grid[idx_g][1] - frames_grid[idx_g - 1][1]
        arc_mm[idx_g] = arc_mm[idx_g - 1] + float(np.hypot(dx_g, dy_g)) / ppm_f
    total_arc_mm = float(arc_mm[-1])

    def _frame_at_arc(s_mm):
        idx_s = int(np.argmin(np.abs(arc_mm - float(s_mm))))
        return float(t_grid[idx_s]), frames_grid[idx_s]

    def _stamp_deco_diamond(canvas, cx, cy, rx_px, ry_px, ang_deg=0.0):
        a_r = float(np.radians(ang_deg))
        ca, sa = float(np.cos(a_r)), float(np.sin(a_r))
        loc = np.array([[rx_px, 0.0], [0.0, ry_px], [-rx_px, 0.0], [0.0, -ry_px]], dtype=np.float32)
        rot = np.column_stack([loc[:, 0] * ca - loc[:, 1] * sa + cx, loc[:, 0] * sa + loc[:, 1] * ca + cy])
        cv2.fillConvexPoly(canvas, np.round(rot).astype(np.int32), 1)

    st = str(style or "botanical").strip().lower()
    if st == "geometric":
        st = "art_deco"
    k_smooth = _disk(0.50 * ppm_f)
    r_web_px = max(1, int(round(float(min_web_mm) * ppm_f)))
    k_web = _disk(float(min_web_mm) * ppm_f)
    r_air_px = max(1, int(round(2.15 * ppm_f)))
    k_air = _disk(2.15 * ppm_f)
    min_motif_px = max(18, int(round(2.7 * ppm_f * ppm_f)))
    # Restrict decorative garland cleanly to the upper arch canopy and discard tiny isolated pockets
    # trapped beneath trees/rooflines so motifs never jump past foreground trees into roof corners.
    upper_canopy = ap_raw & (yy <= ap_top + int(0.46 * ap_h))
    safe_canopy = safe_pierce & upper_canopy
    min_pocket_px = max(180, int(round(22.0 * ppm_f * ppm_f)))
    n_pk, pk_cc, pk_stats, _ = cv2.connectedComponentsWithStats(safe_canopy.astype(np.uint8), connectivity=8)
    if n_pk > 2:
        keep_pk = np.zeros((H, W), dtype=bool)
        for pi in range(1, n_pk):
            if int(pk_stats[pi, cv2.CC_STAT_AREA]) >= min_pocket_px:
                keep_pk |= (pk_cc == pi)
        if keep_pk.any():
            safe_canopy = keep_pk

    def _draw_motif_roi(kind, cx, cy, p1, p2, ang_deg=0.0):
        """Render a single motif into a tight local ROI (y0, y1, x0, x1, mask_bool) for 100x faster placement."""
        if kind == "lotus":
            rad = int(np.ceil(p1 + p2)) + 4
        elif kind == "circle":
            rad = int(np.ceil(p1)) + 4
        else:
            rad = int(np.ceil(max(p1, p2))) + 4
        x0 = max(0, int(np.floor(cx)) - rad)
        x1 = min(W, int(np.ceil(cx)) + rad + 1)
        y0 = max(0, int(np.floor(cy)) - rad)
        y1 = min(H, int(np.ceil(cy)) + rad + 1)
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            return None
        loc = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        lcx, lcy = float(cx) - x0, float(cy) - y0
        if kind == "circle":
            cv2.circle(loc, (int(round(lcx)), int(round(lcy))), max(3, int(round(p1))), 1, -1)
        elif kind == "lotus":
            cv2.circle(loc, (int(round(lcx)), int(round(lcy))), max(3, int(round(p1))), 1, -1)
            for a_p in (0.0, 90.0, 180.0, 270.0):
                rp = np.radians(a_p)
                cv2.circle(
                    loc,
                    (int(round(lcx + p1 * 0.96 * np.cos(rp))), int(round(lcy + p1 * 0.96 * np.sin(rp)))),
                    max(2, int(round(p2))), 1, -1,
                )
        elif kind == "diamond":
            _stamp_deco_diamond(loc, lcx, lcy, p1, p2, ang_deg)
        elif kind == "pill":
            _stamp_pill_slot(loc, lcx, lcy, ang_deg, p1, p2)
        else:
            _stamp_almond_leaf(loc, lcx, lcy, ang_deg, p1, p2)
        return (y0, y1, x0, x1, loc > 0)

    def _run_scale_pass(sc):
        placed = np.zeros((H, W), dtype=bool)
        placed_dil_web = np.zeros((H, W), dtype=bool)
        placed_dil_air = np.zeros((H, W), dtype=bool)
        placed_px = 0

        def _try_commit_roi(roi_spec, use_air_gap=True, stop_at_target=False):
            nonlocal placed_px
            if roi_spec is None:
                return False
            if stop_at_target and placed_px >= int(target_px):
                return False
            y0, y1, x0, x1, m_loc = roi_spec
            # Build mirrored ROI coordinates across W - 1 - x
            mx0 = W - x1
            mx1 = W - x0
            m_fl = np.fliplr(m_loc)
            is_center = (mx0 < x1 and x0 < mx1)

            def _check_and_smooth(ry0, ry1, rx0, rx1, mb):
                if (mb & (~safe_canopy[ry0:ry1, rx0:rx1])).any():
                    return None
                dil_ref = placed_dil_air if use_air_gap else placed_dil_web
                if (mb & dil_ref[ry0:ry1, rx0:rx1]).any():
                    return None
                sm = cv2.morphologyEx(mb.astype(np.uint8), cv2.MORPH_OPEN, k_smooth) > 0
                sm &= upper_canopy[ry0:ry1, rx0:rx1]
                if int(sm.sum()) < min_motif_px:
                    return None
                if (sm & (~safe_canopy[ry0:ry1, rx0:rx1])).any():
                    return None
                if (sm & dil_ref[ry0:ry1, rx0:rx1]).any():
                    return None
                return sm

            def _stamp_into(ry0, ry1, rx0, rx1, sm_b):
                nonlocal placed_px
                add_px = int((sm_b & (~placed[ry0:ry1, rx0:rx1])).sum())
                if add_px <= 0:
                    return
                placed[ry0:ry1, rx0:rx1] |= sm_b
                placed_px += add_px
                py0 = max(0, ry0 - r_air_px)
                py1 = min(H, ry1 + r_air_px)
                px0 = max(0, rx0 - r_air_px)
                px1 = min(W, rx1 + r_air_px)
                sub = placed[py0:py1, px0:px1].astype(np.uint8)
                placed_dil_web[py0:py1, px0:px1] |= (cv2.dilate(sub, k_web) > 0)
                placed_dil_air[py0:py1, px0:px1] |= (cv2.dilate(sub, k_air) > 0)

            if is_center:
                cy0, cy1 = y0, y1
                cx0, cx1 = min(x0, mx0), max(x1, mx1)
                comb = np.zeros((cy1 - cy0, cx1 - cx0), dtype=bool)
                comb[:, x0 - cx0:x1 - cx0] |= m_loc
                comb[:, mx0 - cx0:mx1 - cx0] |= m_fl
                sm = _check_and_smooth(cy0, cy1, cx0, cx1, comb)
                if sm is None:
                    return False
                if mirror_motifs:
                    # Enforce exact symmetry inside centered ROI
                    comb_sm = np.zeros_like(sm)
                    comb_sm |= sm
                    if cx0 + cx1 == W:
                        comb_sm |= np.fliplr(sm)
                    sm = comb_sm & safe_canopy[cy0:cy1, cx0:cx1]
                    if int(sm.sum()) < min_motif_px:
                        return False
                _stamp_into(cy0, cy1, cx0, cx1, sm)
                return True

            if mirror_motifs:
                # Reject if left & right halves are closer than web clearance across centerline
                if mx0 - x1 < r_web_px and x0 - mx1 < r_web_px:
                    gap = max(mx0 - x1, x0 - mx1)
                    if gap < r_web_px:
                        return False
                sm_l = _check_and_smooth(y0, y1, x0, x1, m_loc)
                if sm_l is None:
                    return False
                sm_r = _check_and_smooth(y0, y1, mx0, mx1, m_fl)
                if sm_r is None:
                    return False
                sm_l_sym = sm_l & np.fliplr(sm_r)
                if int(sm_l_sym.sum()) < min_motif_px:
                    return False
                _stamp_into(y0, y1, x0, x1, sm_l_sym)
                _stamp_into(y0, y1, mx0, mx1, np.fliplr(sm_l_sym))
                return True

            ok_any = False
            for ry0, ry1, rx0, rx1, mb in ((y0, y1, x0, x1, m_loc), (y0, y1, mx0, mx1, m_fl)):
                if stop_at_target and placed_px >= int(target_px):
                    break
                sm = _check_and_smooth(ry0, ry1, rx0, rx1, mb)
                if sm is not None:
                    _stamp_into(ry0, ry1, rx0, rx1, sm)
                    ok_any = True
            return ok_any

        d_rim_opts = (3.80 * sc, 4.30 * sc, 3.25 * sc, 3.50, 2.80)
        d_inner_opts = (7.90 * sc, 8.80 * sc, 7.10 * sc, 9.80 * sc)
        s_step_rim = 1.2  # fine arc walk -> exact uniform air-gapped spacing on arch AND glides cleanly into scalloped shoulder pockets!
        allow_air = bool(sc >= base_scale * 0.94)

        if st == "mandala":
            # 1) Central scalloped 4-petal lotus rosette hugging upper apex (steps deeper under inward scallop cusps!)
            px0, py0, ix0, iy0, _, _, _ = frames_grid[0]
            for d0 in (4.55 * sc, 5.25 * sc, 6.00 * sc, 6.75 * sc, 3.95 * sc):
                roi = _draw_motif_roi("lotus", px0 + d0 * ppm_f * ix0, py0 + d0 * ppm_f * iy0, 1.54 * sc * ppm_f, 1.06 * sc * ppm_f)
                if _try_commit_roi(roi, use_air_gap=True):
                    break

            # 2) Continuous graduated pearl-bead tiara tracing the arch rim outward
            s_cur = max(4.2, 5.20 * sc)
            placed_rim = 0
            last_rim_s = 0.0
            while s_cur <= total_arc_mm - 1.0:
                if placed_rim >= 3 and (s_cur - last_rim_s) > 18.0:
                    break
                _, (px, py, ix, iy, _, _, _) = _frame_at_arc(s_cur)
                frac = min(1.0, float(placed_rim) / 6.0)
                r_mm = max(1.04, (1.42 - 0.34 * frac) * sc)
                hit = False
                for d_in in d_rim_opts:
                    roi = _draw_motif_roi("circle", px + d_in * ppm_f * ix, py + d_in * ppm_f * iy, r_mm * ppm_f, 0.0)
                    if _try_commit_roi(roi, use_air_gap=(allow_air and (placed_rim < 2 or s_cur < 15.0))):
                        hit = True
                        break
                if hit:
                    placed_rim += 1
                    last_rim_s = s_cur
                s_cur += s_step_rim

            # 3) Delicate staggered inner concentric pearl scallops (lateral only, never apex face!)
            s_in = max(8.5, 9.60 * sc)
            while s_in <= total_arc_mm - 1.5:
                _, (px, py, ix, iy, _, _, _) = _frame_at_arc(s_in)
                r_mm = max(1.04, 1.16 * sc)
                hit = False
                for d_in in d_inner_opts:
                    roi = _draw_motif_roi("circle", px + d_in * ppm_f * ix, py + d_in * ppm_f * iy, r_mm * ppm_f, 0.0)
                    if _try_commit_roi(roi, use_air_gap=True):
                        hit = True
                        break
                s_in += max(4.6, 5.30 * sc) if hit else 1.8

        elif st == "art_deco":
            # 1) Central faceted 4-point Gatsby Deco diamond (angles >= 50 deg, 0 hairpins)
            px0, py0, ix0, iy0, _, _, _ = frames_grid[0]
            for d0 in (4.15 * sc, 4.85 * sc, 5.65 * sc, 6.40 * sc, 3.60 * sc):
                roi = _draw_motif_roi("diamond", px0 + d0 * ppm_f * ix0, py0 + d0 * ppm_f * iy0, max(4.6, 3.35 * sc * ppm_f), max(2.7, 1.60 * sc * ppm_f), 0.0)
                if _try_commit_roi(roi, use_air_gap=True):
                    break

            # 2) Continuous alternating Gatsby sunburst chevron bars & faceted mini-diamonds along the arch rim
            s_cur = max(4.8, 5.80 * sc)
            placed_rim = 0
            last_rim_s = 0.0
            while s_cur <= total_arc_mm - 1.0:
                if placed_rim >= 3 and (s_cur - last_rim_s) > 18.0:
                    break
                _, (px, py, ix, iy, _, _, ang_t) = _frame_at_arc(s_cur)
                frac = min(1.0, float(placed_rim) / 6.0)
                hit = False
                for d_in in d_rim_opts:
                    cx_m = px + d_in * ppm_f * ix
                    cy_m = py + d_in * ppm_f * iy
                    if placed_rim % 2 == 0:
                        roi = _draw_motif_roi("pill", cx_m, cy_m, max(3.4, (2.35 - 0.38 * frac) * sc * ppm_f), max(2.0, max(1.00, 1.04 * sc) * ppm_f), ang_t + (10.0 - 2.5 * frac))
                    else:
                        roi = _draw_motif_roi("diamond", cx_m, cy_m, max(3.4, (2.05 - 0.25 * frac) * sc * ppm_f), max(2.2, max(1.05, 1.16 * sc) * ppm_f), ang_t)
                    if _try_commit_roi(roi, use_air_gap=(allow_air and (placed_rim < 2 or s_cur < 15.0))):
                        hit = True
                        break
                if hit:
                    placed_rim += 1
                    last_rim_s = s_cur
                s_cur += s_step_rim

            # 3) Staggered lateral geometric inner tier (strictly off-center -> zero face pareidolia!)
            s_in = max(9.2, 10.40 * sc)
            step_in = 0
            while s_in <= total_arc_mm - 1.5:
                _, (px, py, ix, iy, _, _, ang_t) = _frame_at_arc(s_in)
                hit = False
                for d_in in d_inner_opts:
                    cx_m = px + d_in * ppm_f * ix
                    cy_m = py + d_in * ppm_f * iy
                    if step_in % 2 == 0:
                        roi = _draw_motif_roi("diamond", cx_m, cy_m, max(3.4, 2.00 * sc * ppm_f), max(2.2, max(1.05, 1.14 * sc) * ppm_f), ang_t)
                    else:
                        roi = _draw_motif_roi("pill", cx_m, cy_m, max(3.4, 2.15 * sc * ppm_f), max(2.0, max(1.00, 1.02 * sc) * ppm_f), ang_t - 10.0)
                    if _try_commit_roi(roi, use_air_gap=True):
                        hit = True
                        break
                if hit:
                    step_in += 1
                    s_in += max(5.2, 6.10 * sc)
                else:
                    s_in += 1.8

        else:
            # Botanical: sleek continuous curved laurel-wreath arch garland!
            # 1) Horizontal apex crown laurel leaf (NEVER a vertical 90° center nose under twin eyes!)
            px0, py0, ix0, iy0, _, _, ang_t0 = frames_grid[0]
            for d0 in (3.90 * sc, 4.55 * sc, 5.35 * sc, 6.15 * sc, 3.35 * sc):
                roi = _draw_motif_roi("leaf", px0 + d0 * ppm_f * ix0, py0 + d0 * ppm_f * iy0, max(4.2, 2.85 * sc * ppm_f), max(2.2, max(1.08, 1.18 * sc) * ppm_f), ang_t0)
                if _try_commit_roi(roi, use_air_gap=True):
                    break

            # 2) Continuous flowing laurel leaves hugging the upper arch curve symmetrically outward
            s_cur = max(4.6, 5.60 * sc)
            placed_rim = 0
            last_rim_s = 0.0
            while s_cur <= total_arc_mm - 1.0:
                if placed_rim >= 3 and (s_cur - last_rim_s) > 18.0:
                    break
                _, (px, py, ix, iy, _, _, ang_t) = _frame_at_arc(s_cur)
                frac = min(1.0, float(placed_rim) / 5.0)
                rx_m = max(1.78, (2.36 - 0.50 * frac) * sc)
                ry_m = max(1.00, (1.12 - 0.12 * frac) * sc)
                tilt_m = 9.0 - 3.0 * frac
                hit = False
                for d_in in d_rim_opts:
                    for tl_try in ((tilt_m, 0.0) if placed_rim >= 2 else (tilt_m,)):
                        roi = _draw_motif_roi("leaf", px + d_in * ppm_f * ix, py + d_in * ppm_f * iy, max(3.4, rx_m * ppm_f), max(2.0, ry_m * ppm_f), ang_t + tl_try)
                        if _try_commit_roi(roi, use_air_gap=(allow_air and (placed_rim < 2 or s_cur < 15.0))):
                            hit = True
                            break
                    if hit:
                        break
                if hit:
                    placed_rim += 1
                    last_rim_s = s_cur
                s_cur += s_step_rim

            # 3) Delicate staggered inner vine-leaf buds along lateral flanks (strictly s >= 9.4mm, zero center nose!)
            s_in = max(9.4, 10.40 * sc)
            while s_in <= total_arc_mm - 1.5:
                _, (px, py, ix, iy, _, _, ang_t) = _frame_at_arc(s_in)
                hit = False
                for d_in in d_inner_opts:
                    roi = _draw_motif_roi("leaf", px + d_in * ppm_f * ix, py + d_in * ppm_f * iy, max(3.4, max(1.85, 2.08 * sc) * ppm_f), max(2.0, max(1.00, 1.04 * sc) * ppm_f), ang_t - 12.0)
                    if _try_commit_roi(roi, use_air_gap=True):
                        hit = True
                        break
                s_in += max(5.4, 6.30 * sc) if hit else 1.8

        # Optional deeper-canopy fill ONLY when sparse/bokeh-perforated skies still fall below target_px.
        # Keep near-apex band clean (d_in <= 11.5mm) and only step deeper on wide lateral flanks (|theta| >= 22°).
        if placed_px < int(target_px):
            s_ex = max(8.5, 9.5 * sc)
            while s_ex <= total_arc_mm - 1.5 and placed_px < int(target_px):
                t_ex, (px, py, ix, iy, _, _, ang_t) = _frame_at_arc(s_ex)
                d_ex_opts = (
                    (11.2 * sc, 14.8 * sc, 18.4 * sc, 22.0 * sc, 25.6 * sc)
                    if (t_ex >= 22.0 or int(target_px) > 2200)
                    else (11.2 * sc, 14.8 * sc)
                )
                for d_in in d_ex_opts:
                    if placed_px >= int(target_px):
                        break
                    cx_m = px + d_in * ppm_f * ix
                    cy_m = py + d_in * ppm_f * iy
                    if st == "mandala":
                        r_ex_mm = max(1.10, (1.60 if int(target_px) > 2200 else 1.28) * sc)
                        roi = _draw_motif_roi("circle", cx_m, cy_m, r_ex_mm * ppm_f, 0.0)
                    elif st == "art_deco":
                        roi = _draw_motif_roi("pill", cx_m, cy_m, max(3.5, 2.25 * sc * ppm_f), max(2.0, max(1.00, 1.04 * sc) * ppm_f), ang_t + 12.0)
                    else:
                        roi = _draw_motif_roi("leaf", cx_m, cy_m, max(3.5, 2.30 * sc * ppm_f), max(2.0, max(1.00, 1.06 * sc) * ppm_f), ang_t - 14.0)
                    _try_commit_roi(roi, use_air_gap=False, stop_at_target=True)
                s_ex += max(4.6, 5.2 * sc) if int(target_px) > 2200 else max(5.4, 6.2 * sc)

        if mirror_motifs:
            placed = placed | np.fliplr(placed)
        return placed & safe_canopy

    # Try refined standard scale first; fall back to sleek compact rim-border scale if tight arches need wider span
    best_cand = None
    best_score = -1.0
    is_small_canvas = min(ap_w, ap_h) < int(round(90.0 * ppm_f))
    min_needed_px = 250 if is_small_canvas else (int(target_px) if int(target_px) > 2200 else min(int(target_px), 950))
    for sc_mult in (1.0, 0.86, 0.78):
        cand = _run_scale_pass(base_scale * sc_mult)
        area_px = int(cand.sum())
        if area_px < 250:
            continue
        n_cut, n_l, n_r, l_th, r_th = _lace_continuity_stats(cand, abs_theta, W)
        # Hard anti-pareidolia gate: NEVER accept a truncated 3-hole or 4-hole apex cluster!
        if n_cut < 5:
            continue
        if not is_small_canvas and (n_cut < 6 or min(n_l, n_r) < 2 or min(l_th, r_th) < 18.0):
            continue
        # Score rewards continuous multi-pair lateral span (>=7 cutouts, |theta|>=22 deg on both flanks)
        meets_full = (
            area_px >= min_needed_px
            and n_cut >= 7
            and min(n_l, n_r) >= 3
            and min(l_th, r_th) >= 22.0
        )
        sc_val = (10000.0 if meets_full else 0.0) + 250.0 * min(n_cut, 16) + 40.0 * min(l_th, r_th) + 0.25 * min(area_px, 2600)
        if sc_val > best_score:
            best_score = sc_val
            best_cand = cand
        if meets_full:
            break

    return best_cand


def _build_foam_safe_rim_lace(ap_raw, ap_dist_mm, ppm, style, text_excl_sym, t_span=52.0, pier_in_mm=2.74):
    """Build a razor-slim sculpted architectural inner-bevel fillet strictly hugging the inner frame lip."""
    H, W = ap_raw.shape
    ys_ap, xs_ap = np.where(ap_raw)
    if len(ys_ap) < 200:
        return None
    ap_top, ap_bot = int(ys_ap.min()), int(ys_ap.max())
    ap_left, ap_right = int(xs_ap.min()), int(xs_ap.max())
    ap_w = max(1, ap_right - ap_left + 1)
    ap_h = max(1, ap_bot - ap_top + 1)
    ap_cx = 0.5 * (W - 1)
    ppm_f = max(float(ppm), 1e-6)
    scale = float(np.clip(min(ap_w, ap_h) / (155.0 * ppm_f), 0.80, 1.05))

    yy, xx = np.mgrid[0:H, 0:W]
    cy_ref = float(ap_top) + 0.44 * float(ap_h)
    rx_ref = max(10.0, 0.5 * float(ap_w))
    ry_ref = max(10.0, 0.44 * float(ap_h))
    nx = (xx.astype(np.float32) - float(ap_cx)) / rx_ref
    ny = (yy.astype(np.float32) - cy_ref) / ry_ref
    theta_deg = np.degrees(np.arctan2(-nx, -ny))
    abs_theta = np.abs(theta_deg)

    # Sample upper-left rim polyline by true cumulative arc length (mm) for even contour-hugging beading/waves
    ts = float(np.clip(t_span, 30.0, 68.0))
    rim_pts_m = ap_raw & (ap_dist_mm <= 1.25) & (abs_theta <= 82.0) & (yy <= ap_top + int(0.48 * ap_h))
    ry_pts, rx_pts = np.where(rim_pts_m)
    if len(ry_pts) < 20:
        return None
    r_thetas = theta_deg[ry_pts, rx_pts]

    def _rim_xy(t_deg):
        idx = int(np.argmin(np.abs(r_thetas - float(t_deg))))
        return float(rx_pts[idx]), float(ry_pts[idx])

    t_grid = np.linspace(0.0, ts, int(round(ts * 2.0)) + 1, dtype=np.float32)
    pts_grid = [_rim_xy(float(tg)) for tg in t_grid]
    arc_mm = np.zeros(len(t_grid), dtype=np.float32)
    for idx_g in range(1, len(t_grid)):
        arc_mm[idx_g] = arc_mm[idx_g - 1] + float(np.hypot(
            pts_grid[idx_g][0] - pts_grid[idx_g - 1][0],
            pts_grid[idx_g][1] - pts_grid[idx_g - 1][1],
        )) / ppm_f
    total_arc_mm = max(10.0, float(arc_mm[-1]))

    # Sculpted pierced architectural filigree valance: outer_rib_mm + bevel_ring (>=4.75mm) seats 4x-downsampled
    # 1.6mm foam dots continuously across all 3 styles (0 FLAT_GLUE!), while >=1.82mm inner rib stays peel-safe.
    # Use a sleek, smooth, contour-parallel rim profile (NO bumpy scalloped polka-dot sky tongue!).
    outer_rib_mm = float(np.clip(max(2.25, float(pier_in_mm) - 0.18), 2.25, 2.75))
    val_depth_mm = max(outer_rib_mm + 5.15, 7.9 * scale)
    val_depth_mm = float(np.clip(val_depth_mm, 7.4, 8.2))
    max_in_mm = val_depth_mm + 0.35
    u = np.clip(abs_theta / max(1.0, ts), 0.0, 1.0)
    t_end = np.clip((1.0 - u) / 0.16, 0.0, 1.0)
    env_end = t_end * t_end * (3.0 - 2.0 * t_end)
    in_arc = ap_raw & (ap_dist_mm <= max_in_mm) & (abs_theta <= ts) & (yy <= ap_top + int(0.45 * ap_h))
    s_pix = np.interp(np.clip(abs_theta, 0.0, ts), t_grid, arc_mm).astype(np.float32)

    # Smoothly feather the valance depth to 0 approaching any protected exclusion zone (warm clouds, foliage, text)
    if text_excl_sym is not None and np.any(text_excl_sym & ap_raw):
        excl_dist_mm = cv2.distanceTransform((~text_excl_sym).astype(np.uint8), cv2.DIST_L2, 5) / ppm_f
        excl_t = np.clip((excl_dist_mm - 0.30) / 2.6, 0.0, 1.0)
        excl_env = excl_t * excl_t * (3.0 - 2.0 * excl_t)
    else:
        excl_env = np.ones((H, W), dtype=np.float32)

    st = str(style or "botanical").strip().lower()
    if st == "geometric":
        st = "art_deco"

    d_prof = (val_depth_mm * env_end).astype(np.float32)

    d_eff = np.minimum(max_in_mm, d_prof) * excl_env
    pos = in_arc & (ap_dist_mm <= d_eff) & (~text_excl_sym)
    # Pad (~ap_raw) solid during morphological smoothing & mirror symmetrization so BOTH the smoothing
    # AND half-pixel even-width parity leave the outer ap_raw bevel seam 100% flush (0 dotted 1-px gaps!)
    # while keeping the entire inner decorative contour strictly mirror-symmetric!
    pos_pad = pos | (~ap_raw)
    pos_pad = cv2.morphologyEx(pos_pad.astype(np.uint8), cv2.MORPH_CLOSE, _disk(0.60 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
    pos_pad = cv2.morphologyEx(pos_pad.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.48 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=1) > 0
    pos_pad = pos_pad & np.fliplr(pos_pad)
    sym_pos = pos_pad & in_arc & (~text_excl_sym)
    # Keep only substantial components anchored directly to the inner aperture rim
    n_sp, cc_sp, st_sp, _ = cv2.connectedComponentsWithStats(sym_pos.astype(np.uint8), connectivity=8)
    if n_sp > 1:
        rim_touch = ap_raw & (ap_dist_mm <= 0.85)
        keep_sp = np.zeros((H, W), dtype=bool)
        for ci_sp in range(1, n_sp):
            if int(st_sp[ci_sp, cv2.CC_STAT_AREA]) < 140:
                continue
            comp_sp = cc_sp == ci_sp
            if (comp_sp & rim_touch).any():
                keep_sp |= comp_sp
        sym_pos = keep_sp
    if int(sym_pos.sum()) < 250:
        return None

    # Carve GENUINE, peel-safe pierced filigree voids strictly inside the valance with >= 1.82mm inner rib AND
    # >= outer_rib_mm continuous outer rim rib (so outer rim + bevel_ring >= 4.75mm seats foam dots continuously
    # across all 3 styles -> 0 needle slits, 0 detached islands, 0 FLAT_GLUE!).
    rib_mm = 1.82
    safe_void_zone = (
        (cv2.erode(
            sym_pos.astype(np.uint8),
            _disk(rib_mm * ppm_f),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0)
        & (ap_dist_mm >= outer_rib_mm)
    )
    safe_void_zone &= np.fliplr(safe_void_zone)

    sym_voids = np.zeros((H, W), dtype=bool)
    if safe_void_zone.any():
        # Strict 1 px interior erosion + medial EDT field so EVERY committed primitive lies 100% unclipped
        # strictly inside safe_void_zone (ZERO flat-bottomed sheared pentagons or clipped asymmetric blobs!)
        safe_inner = cv2.erode(
            safe_void_zone.astype(np.uint8),
            np.ones((3, 3), dtype=np.uint8),
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        ) > 0
        safe_inner &= np.fliplr(safe_inner)
        svz_dist_mm = cv2.distanceTransform(safe_inner.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f

        # Compute inward normals from smoothed aperture distance for contour-aligned filigree cutouts
        ap_dist_sm = cv2.GaussianBlur(ap_dist_mm.astype(np.float32), (0, 0), sigmaX=max(1.5, 1.6 * ppm_f))
        ap_gx = cv2.Sobel(ap_dist_sm, cv2.CV_32F, 1, 0, ksize=5)
        ap_gy = cv2.Sobel(ap_dist_sm, cv2.CV_32F, 0, 1, ksize=5)
        k_web_v = _disk(1.85 * ppm_f)
        placed_dil = np.zeros((H, W), dtype=bool)
        min_v_px = max(14, int(round(2.0 * ppm_f * ppm_f)))

        def _frame_at_s(s_mm):
            idx_s = int(np.argmin(np.abs(arc_mm - float(s_mm))))
            px, py = pts_grid[idx_s]
            gx_v = float(ap_gx[min(H - 1, max(0, int(round(py)))), min(W - 1, max(0, int(round(px))))])
            gy_v = float(ap_gy[min(H - 1, max(0, int(round(py)))), min(W - 1, max(0, int(round(px))))])
            gn = float(np.hypot(gx_v, gy_v))
            if gn > 1e-5:
                ix, iy = gx_v / gn, gy_v / gn
            else:
                vx, vy = float(ap_cx) - px, cy_ref - py
                vn = max(1e-5, float(np.hypot(vx, vy)))
                ix, iy = vx / vn, vy / vn
            ang_t = float(np.degrees(np.arctan2(ix, -iy)))
            return px, py, ix, iy, ang_t

        def _medial_center_along_ray(px, py, ix, iy):
            """Locate peak inscribed radius point inside safe_inner along the inward normal ray."""
            d_lo = outer_rib_mm + 0.55
            d_hi = max(d_lo + 0.5, val_depth_mm - rib_mm - 0.35)
            n_samp = max(9, int(round((d_hi - d_lo) * ppm_f)))
            best_r, best_x, best_y = -1.0, px + 0.5 * (d_lo + d_hi) * ppm_f * ix, py + 0.5 * (d_lo + d_hi) * ppm_f * iy
            for d_s in np.linspace(d_lo, d_hi, n_samp):
                tx = px + float(d_s) * ppm_f * ix
                ty = py + float(d_s) * ppm_f * iy
                ixi, iyi = int(round(tx)), int(round(ty))
                if 0 <= iyi < H and 0 <= ixi < W:
                    rv = float(svz_dist_mm[iyi, ixi])
                    if rv > best_r:
                        best_r, best_x, best_y = rv, tx, ty
            return best_x, best_y, best_r

        def _try_pierce(m_cand, is_center=False):
            """Commit an analytical filigree void ONLY if 100% strictly inside safe_inner (NEVER bitwise-clip!)."""
            cand_b = np.asarray(m_cand, dtype=bool)
            if not cand_b.any():
                return False
            if is_center:
                cand_c = cand_b | np.fliplr(cand_b)
                if (cand_c & (~safe_inner)).any():
                    return False
                if int(cand_c.sum()) < min_v_px or (cand_c & placed_dil).any():
                    return False
                sym_voids[:] |= cand_c
                placed_dil[:] |= (cv2.dilate(cand_c.astype(np.uint8), k_web_v) > 0)
                return True
            if (cand_b & (~safe_inner)).any():
                return False
            cand_r = np.fliplr(cand_b)
            if (cand_r & (~safe_inner)).any():
                return False
            if int(cand_b.sum()) < min_v_px:
                return False
            if (cand_b & placed_dil).any() or (cand_r & placed_dil).any():
                return False
            # Keep >= 1.85mm solid rib across mirror centerline
            if (cv2.dilate(cand_b.astype(np.uint8), k_web_v) > 0)[cand_r].any():
                return False
            pair = cand_b | cand_r
            sym_voids[:] |= pair
            placed_dil[:] |= (cv2.dilate(pair.astype(np.uint8), k_web_v) > 0)
            return True

        # 1) Center apex pierced keystone motif (centered on exact vertical axis ap_cx for perfect mirror symmetry)
        px0, py0, ix0, iy0, ang0 = _frame_at_s(0.0)
        cx0_m, cy0_m, r0_avail = _medial_center_along_ray(float(ap_cx), py0, 0.0, 1.0)
        if r0_avail >= 0.95:
            for sc_try in (1.0, 0.90, 0.82):
                if st == "mandala":
                    rm0_mm = min(1.38 * scale * sc_try, max(0.95, r0_avail - 0.18))
                    if rm0_mm < 0.95:
                        continue
                    m0 = _circle_mask(H, W, float(ap_cx), cy0_m, rm0_mm * ppm_f)
                elif st == "art_deco":
                    rx0 = max(3.6, 2.45 * scale * sc_try * ppm_f)
                    ry0 = max(2.2, min(1.30 * scale * sc_try, max(0.95, r0_avail - 0.18)) * ppm_f)
                    m0 = _diamond_mask(H, W, float(ap_cx), cy0_m, rx0, ry0, 0.0)
                else:
                    rx0 = max(3.6, 2.50 * scale * sc_try * ppm_f)
                    ry0 = max(2.1, min(1.22 * scale * sc_try, max(0.95, r0_avail - 0.18)) * ppm_f)
                    m0 = _leaf_mask(H, W, float(ap_cx), cy0_m, rx0, ry0, 0.0)
                if _try_pierce(m0, is_center=True):
                    break

        # 2) Symmetric pierced filigree garland walking outward along exact medial axis of safe_inner
        #    (strict unclipped containment -> crisp circles/leaves/diamonds; rejects narrow tapered tips cleanly!)
        def _walk_garland(s_start, s_step_bot, s_step_other, sc_cascade):
            s_c = float(s_start)
            s_idx = 0
            while s_c <= total_arc_mm - max(3.6, 5.0 * scale):
                px, py, ix, iy, ang_t = _frame_at_s(s_c)
                cxm, cym, r_avail = _medial_center_along_ray(px, py, ix, iy)
                hit = False
                if r_avail >= 0.92:
                    for sc_try in sc_cascade:
                        if st == "mandala":
                            rm_mm = min((1.24 - 0.05 * min(s_idx, 3)) * scale * sc_try, r_avail - 0.16)
                            if rm_mm < 0.95:
                                continue
                            mc = _circle_mask(H, W, cxm, cym, rm_mm * ppm_f)
                        elif st == "art_deco":
                            ry_mm = min(max(0.95, 1.18 * scale * sc_try), r_avail - 0.14)
                            if ry_mm < 0.92:
                                continue
                            rx_mm = max(ry_mm * 1.16, min(1.85 * scale * sc_try, 1.38 * r_avail))
                            if s_idx % 2 == 0:
                                mc = np.zeros((H, W), dtype=np.uint8)
                                _stamp_pill_slot(mc, cxm, cym, ang_t, max(3.2, rx_mm * ppm_f), max(2.0, ry_mm * ppm_f))
                                mc = mc > 0
                            else:
                                mc = _diamond_mask(H, W, cxm, cym, max(3.2, rx_mm * ppm_f), max(2.1, ry_mm * ppm_f), ang_t)
                        else:
                            ry_mm = min(max(0.95, 1.16 * scale * sc_try), r_avail - 0.14)
                            if ry_mm < 0.92:
                                continue
                            rx_mm = max(ry_mm * 1.16, min(1.82 * scale * sc_try, 1.38 * r_avail))
                            mc = _leaf_mask(
                                H, W, cxm, cym,
                                max(3.2, rx_mm * ppm_f),
                                max(2.0, ry_mm * ppm_f),
                                ang_t,
                            )
                        if _try_pierce(mc, is_center=False):
                            hit = True
                            break
                if hit:
                    s_idx += 1
                    s_c += s_step_bot if st == "botanical" else s_step_other
                else:
                    s_c += 1.4

        # Primary: clean, contour-hugging flush rim arcade windows (mandala=round scallop, botanical=pointed lancet,
        # art_deco=stepped ziggurat) — ZERO floating polka dots!
        d_arc_lo = outer_rib_mm + 0.35
        h_arc = float(np.clip(val_depth_mm - d_arc_lo - rib_mm - 0.55, 2.0, 2.8))
        arc_v = _rim_arcade_voids(
            ap_raw, ap_dist_mm, ppm_f, st, safe_inner, d_lo_mm=d_arc_lo, h_mm=h_arc,
            side="top", min_web_mm=1.85, min_windows=3,
        )
        if not arc_v.any():
            ap_sm = cv2.morphologyEx(ap_raw.astype(np.uint8), cv2.MORPH_CLOSE, _disk(5.5 * ppm_f)) > 0
            ap_sm_dist = cv2.distanceTransform(ap_sm.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f
            arc_v = _rim_arcade_voids(
                ap_sm, ap_sm_dist, ppm_f, st, safe_inner, d_lo_mm=d_arc_lo, h_mm=h_arc,
                side="top", min_web_mm=1.85, min_windows=3,
            )
        if arc_v.any():
            sym_voids[:] |= arc_v
        else:
            _walk_garland(max(4.6, 5.6 * scale), max(5.2, 6.0 * scale), max(4.6, 5.4 * scale), (1.0, 0.90, 0.82))
            n_placed_v = cv2.connectedComponents(sym_voids.astype(np.uint8), connectivity=8)[0] - 1
            if 0 < n_placed_v < 3:
                _walk_garland(max(3.6, 4.4 * scale), max(4.0, 4.6 * scale), max(3.8, 4.4 * scale), (0.85, 0.78))
                n_placed_v = cv2.connectedComponents(sym_voids.astype(np.uint8), connectivity=8)[0] - 1
                if n_placed_v < 3:
                    sym_voids[:] = False

    net_pos = sym_pos & (~sym_voids)
    if int(net_pos.sum()) < 250:
        return None
    return {"pos": sym_pos, "voids": sym_voids, "net": net_pos, "t_span": ts}


def _count_bg_void_merges(mask_bool, ppm_f, min_neck_mm=1.20, min_void_mm2=1.5):
    """Count ring-pinch background void merges under exact-EDT opening (matches peel-integrity audit)."""
    m_u8 = np.asarray(mask_bool, dtype=np.uint8)
    if not m_u8.any():
        return 0
    pad = 6
    pad_b = np.pad(m_u8, pad, mode="constant", constant_values=0)
    n_vb, cc_b, st_b, _ = cv2.connectedComponentsWithStats((pad_b == 0).astype(np.uint8), connectivity=4)
    ext_lbl = int(cc_b[0, 0])
    min_void_px = max(4, int(round(float(min_void_mm2) * float(ppm_f) * float(ppm_f))))
    sig_b = [ext_lbl]
    for lb in range(1, n_vb):
        if lb != ext_lbl and int(st_b[lb, cv2.CC_STAT_AREA]) >= min_void_px:
            sig_b.append(lb)
    if len(sig_b) <= 1:
        return 0

    r_px = 0.5 * float(min_neck_mm) * float(ppm_f)
    edt_b = cv2.distanceTransform((pad_b > 0).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    core = edt_b >= r_px
    if not core.any():
        return len(sig_b) - 1
    probe_pad = (cv2.distanceTransform((~core).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE) <= r_px) & (pad_b > 0)
    _n_va, cc_a = cv2.connectedComponents((~probe_pad).astype(np.uint8), connectivity=4)
    b_to_a = np.zeros(n_vb, dtype=np.int32)
    b_to_a[cc_b.ravel()] = cc_a.ravel()
    groups = {}
    for lb in sig_b:
        groups.setdefault(int(b_to_a[lb]), []).append(lb)
    return sum(len(lbs) - 1 for lbs in groups.values() if len(lbs) >= 2)


def _filter_voids_ring_pinch_safe(voids_bool, sheet_solids, ppm_f, min_clear_mm=1.50, min_voids=3):
    """Retain only mirror-symmetric void pairs staying >= min_clear_mm clear of ALL existing voids on every target sheet."""
    if voids_bool is None or not voids_bool.any():
        return np.zeros_like(voids_bool, dtype=bool)
    H, W = voids_bool.shape
    if not sheet_solids:
        return voids_bool.copy()

    # Precompute Euclidean distance to existing background voids (+ exterior canvas edge) on every target sheet
    safe_bg_list = []
    for sol in sheet_solids:
        sol_b = np.asarray(sol, dtype=bool)
        d_mm = ndimage.distance_transform_edt(np.pad(sol_b, 1, constant_values=False))[1:-1, 1:-1] / float(ppm_f)
        safe_bg_list.append((sol_b, d_mm >= float(min_clear_mm)))

    n_cc, cc, stats, cent = cv2.connectedComponentsWithStats(voids_bool.astype(np.uint8), connectivity=8)
    cx_mid = 0.5 * float(W - 1)
    kept = np.zeros((H, W), dtype=bool)
    visited = set()
    for ci in range(1, n_cc):
        if ci in visited or int(stats[ci, cv2.CC_STAT_AREA]) < 12:
            continue
        comp = cc == ci
        pair = comp | np.fliplr(comp)
        # Mark mirrored partner component(s) visited so pairs are evaluated atomically
        for cj in np.unique(cc[pair]):
            if cj > 0:
                visited.add(int(cj))
        ok_all = True
        for sol_b, safe_bg in safe_bg_list:
            # If sheet is already completely empty over pair, carving is a safe no-op; otherwise require >= min_clear_mm
            if (sol_b & pair).any() and (pair & (~safe_bg)).any():
                ok_all = False
                break
        if ok_all:
            kept |= pair
    if min_voids > 0:
        n_kept = cv2.connectedComponents(kept.astype(np.uint8), connectivity=8)[0] - 1
        if n_kept < min_voids:
            return np.zeros((H, W), dtype=bool)
    return kept


def _arcade_profile(style, h_mm):
    """Return (half_len_mm, profile(u), nominal_area_factor) for one arcade window of the given style.

    mandala = round scallop, botanical = pointed lancet, art_deco = stepped ziggurat. u in [-1, 1] runs along
    the rim; profile(u) in [0, 1] scales the window height h_mm; area = factor * half_len * h.
    """
    st = str(style or "botanical").strip().lower()
    if st == "mandala":
        return float(np.clip(0.86 * h_mm, 2.2, 3.0)), (lambda u: np.sqrt(np.clip(1.0 - u * u, 0.0, 1.0))), 0.5 * np.pi
    if st in ("art_deco", "geometric"):
        return float(np.clip(1.05 * h_mm, 2.8, 3.8)), (lambda u: np.where(np.abs(u) <= 0.45, 1.0, 0.58)), 1.538
    return float(np.clip(0.66 * h_mm, 1.9, 2.6)), (lambda u: np.clip(1.0 - np.abs(u), 0.0, 1.0) ** 0.55), 2.0 / 1.55


def _rim_arcade_voids(ap_raw, ap_dist_mm, ppm_f, style, allow, d_lo_mm, h_mm, side="top", min_web_mm=1.85, min_windows=3):
    """Carve a contiguous mirror-symmetric arcade of arched windows concentric with the aperture rim.

    Windows live in local rim coordinates (t along the rim tangent, n = distance to the rim): each sits on a
    rim-parallel baseline n = d_lo_mm and rises h_mm toward the aperture centre, so it hugs the contour instead of
    floating as a dot. The run walks outward from the mirror axis and stops at the first bay that does not fit
    wholly inside `allow` (no orphaned windows). Returns a bool void mask, empty if < min_windows fit.
    """
    H, W = ap_raw.shape
    empty = np.zeros((H, W), dtype=bool)
    allow = np.asarray(allow, dtype=bool)
    allow = allow & np.fliplr(allow)
    if h_mm < 1.6 or not allow.any():
        return empty
    cnts, _ = cv2.findContours(ap_raw.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return empty
    cpts = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float32)
    n_c = len(cpts)
    ap_cx = 0.5 * float(W - 1)
    near_axis = np.where(np.abs(cpts[:, 0] - ap_cx) <= 1.5)[0]
    if n_c < 40 or len(near_axis) == 0:
        return empty
    i0 = int(near_axis[np.argmin(cpts[near_axis, 1])] if side == "top" else near_axis[np.argmax(cpts[near_axis, 1])])
    step = 1 if cpts[(i0 + 3) % n_c, 0] >= cpts[(i0 - 3) % n_c, 0] else -1
    path = cpts[(i0 + step * np.arange(n_c)) % n_c]
    off_right = path[5:, 0] < ap_cx - 0.5
    path = path[:int(np.argmax(off_right)) + 5] if off_right.any() else path
    if len(path) < 20:
        return empty
    arc = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(path[:, 0]), np.diff(path[:, 1])))]) / ppm_f
    tan = np.gradient(ndimage.gaussian_filter1d(path, sigma=max(2.0, 1.5 * ppm_f), axis=0, mode="nearest"), axis=0)
    tan /= np.maximum(1e-6, np.hypot(tan[:, 0], tan[:, 1]))[:, None]

    a_mm, prof, area_fac = _arcade_profile(style, h_mm)
    nominal_px = area_fac * a_mm * h_mm * ppm_f * ppm_f
    pitch = 2.0 * a_mm + max(2.0, float(min_web_mm)) + 0.15
    k_web = _disk(min_web_mm * ppm_f)
    k_round = _disk(0.40 * ppm_f)
    roi_r = int(np.ceil((a_mm + d_lo_mm + h_mm + 1.5) * ppm_f))

    def _window(s_mm):
        i = int(np.argmin(np.abs(arc - s_mm)))
        if abs(float(arc[i]) - s_mm) > 1.0:
            return None
        px, py = float(path[i, 0]), float(path[i, 1])
        tx, ty = float(tan[i, 0]), float(tan[i, 1])
        nx_, ny_ = -ty, tx
        qx, qy = int(round(px + 3.0 * nx_)), int(round(py + 3.0 * ny_))
        if not (0 <= qx < W and 0 <= qy < H and ap_raw[qy, qx]):
            nx_, ny_ = -nx_, -ny_
        x0, x1 = max(0, int(px) - roi_r), min(W, int(px) + roi_r + 1)
        y0, y1 = max(0, int(py) - roi_r), min(H, int(py) + roi_r + 1)
        yy_r, xx_r = np.mgrid[y0:y1, x0:x1]
        dx, dy = xx_r - px, yy_r - py
        u = (dx * tx + dy * ty) / (a_mm * ppm_f)
        n = ap_dist_mm[y0:y1, x0:x1]
        win = np.zeros((H, W), dtype=bool)
        win[y0:y1, x0:x1] = (np.abs(u) <= 1.0) & ((dx * nx_ + dy * ny_) > 0) & (n >= d_lo_mm) & (n <= d_lo_mm + h_mm * prof(u))
        win = cv2.morphologyEx(win.astype(np.uint8), cv2.MORPH_OPEN, k_round) > 0
        n_w, lab_w, st_w, _ = cv2.connectedComponentsWithStats(win.astype(np.uint8), connectivity=8)
        if n_w < 2:
            return None
        return lab_w == (1 + int(np.argmax(st_w[1:, cv2.CC_STAT_AREA])))

    def _fit(win, placed_dil, center):
        if win is None:
            return None
        full = win | np.fliplr(win)
        if (full & ~allow).any() or (full & placed_dil).any():
            return None
        area = int(full.sum()) if center else int(win.sum())
        if not (0.72 * nominal_px <= area <= 1.35 * nominal_px):
            return None
        if not center and ((cv2.dilate(win.astype(np.uint8), k_web) > 0) & np.fliplr(win)).any():
            return None
        return full

    best_score, best = (0, 0), empty
    for s_start in (0.0, 0.5 * pitch):
        voids, placed_dil, n_win, s_c = empty.copy(), empty.copy(), 0, s_start
        while s_c <= float(arc[-1]) - a_mm:
            center = s_c == 0.0
            hit = None
            for slip in ((0.0,) if center else (0.0, 0.7, 1.4, 2.1)):
                hit = _fit(_window(s_c + slip), placed_dil, center)
                if hit is not None:
                    s_c += slip
                    break
            if hit is None:
                if n_win > 0 and side != "bottom":
                    break
                s_c += 1.5
                continue
            voids |= hit
            placed_dil |= cv2.dilate(hit.astype(np.uint8), k_web) > 0
            n_win += 1 if center else 2
            s_c += pitch
        if (n_win, int(voids.sum())) > best_score:
            best_score, best = (n_win, int(voids.sum())), voids
    return best if best_score[0] >= min_windows else empty


def _carve_lower_oval_counter_crest(ap_raw, ap_dist_mm, ppm_f, style, safe_lower_mask, min_voids=3):
    """Carve a rim-hugging lower-oval arcade (never floating dots) strictly inside safe_lower_mask."""
    if safe_lower_mask is None or int(safe_lower_mask.sum()) < 400:
        return np.zeros_like(ap_raw, dtype=bool)
    # Baseline just inside the mask's 1.8 mm rim setback; 2.6 mm windows fit cleanly inside shoulder pockets.
    for h_try in (2.8, 2.4, 2.0):
        res = _rim_arcade_voids(
            ap_raw, ap_dist_mm, ppm_f, style, safe_lower_mask, d_lo_mm=2.05, h_mm=h_try, side="bottom", min_windows=max(2, min_voids - 1),
        )
        if res.any():
            return res
    return np.zeros_like(ap_raw, dtype=bool)


def carve_safe_interior_motifs(
    masks,
    img_rgb,
    ppm,
    pad_px=0,
    style="none",
    text_boxes=None,
    frame_shape="arch",
    colors=None,
    n_bevel_steps=2,
    text_margin_mm=5.5,
):
    """Sculpt visible, peel-safe, foam-stable harmonious inner-aperture filigree strictly inside MatFrame."""
    out = [m.copy() for m in masks]
    if len(out) < 2 or frame_shape in (None, "", "none") or str(style or "").strip().lower() in ("", "none"):
        return out
    if colors is not None:
        uniq = {str(c).strip().upper() for c in colors if str(c).strip()}
        if len(uniq) <= 1:
            return out

    H, W = out[0].shape
    ppm_f = max(float(ppm), 1e-6)
    in_h, in_w = max(1, H - 2 * int(pad_px)), max(1, W - 2 * int(pad_px))
    n_bev = max(0, int(n_bevel_steps))

    fitted_full = None
    if img_rgb is not None:
        fitted = fit_image_to_interior(img_rgb, float(in_w) / ppm_f, float(in_h) / ppm_f, ppm=ppm_f)
        if fitted.shape[:2] != (in_h, in_w):
            fitted = cv2.resize(fitted, (in_w, in_h), interpolation=cv2.INTER_AREA)
        fitted_full = np.zeros((H, W, 3), dtype=np.uint8)
        fitted_full[int(pad_px):int(pad_px) + in_h, int(pad_px):int(pad_px) + in_w] = fitted

    # Exact visible MatFrame fm0 aperture window via custom_frames_v2 SSOT (0 px modified outside outer frame!)
    ap_raw = _build_exact_aperture_window(
        H, W, int(pad_px), ppm_f, frame_shape, text_boxes=text_boxes,
        n_bevel_steps=n_bev, text_margin_mm=text_margin_mm,
    )
    if not ap_raw.any():
        return out
    ap_dist_mm = cv2.distanceTransform(ap_raw.astype(np.uint8), cv2.DIST_L2, 5) / ppm_f

    text_excl = np.zeros((H, W), dtype=bool)
    tpad = int(round(6.0 * ppm_f))
    for tb in text_boxes or []:
        if "bbox_px" in tb:
            x1, y1, x2, y2 = tb["bbox_px"]
            text_excl[
                max(0, y1 + int(pad_px) - tpad):min(H, y2 + int(pad_px) + tpad),
                max(0, x1 + int(pad_px) - tpad):min(W, x2 + int(pad_px) + tpad),
            ] = True
    text_excl_sym = text_excl | np.fliplr(text_excl)

    # Precompute exact unoccluded visible pixels & occlusion above each layer
    vis_by_layer = [None] * len(out)
    occ_above_by_layer = [None] * len(out)
    occ_above = np.zeros((H, W), dtype=bool)
    for k in range(len(out) - 1, -1, -1):
        occ_above_by_layer[k] = occ_above.copy()
        vis_by_layer[k] = (out[k] > 0) & (~occ_above)
        occ_above |= (out[k] > 0)

    def _layer_lab(k):
        if colors is not None and k < len(colors):
            lb = _hex_to_lab(colors[k])
            if lb is not None:
                return lb
        if fitted_full is not None:
            reg = vis_by_layer[k] & ap_raw
            if int(reg.sum()) >= 20:
                return _rgb_to_lab(np.median(fitted_full[reg], axis=0))
        return None

    ys_ap, xs_ap = np.where(ap_raw)
    if len(ys_ap) < 200:
        return out
    ap_top, ap_bot = int(ys_ap.min()), int(ys_ap.max())
    ap_h = max(1, ap_bot - ap_top + 1)
    ap_w = max(1, int(xs_ap.max()) - int(xs_ap.min()) + 1)
    yy, xx = np.mgrid[0:H, 0:W]
    nx = (xx.astype(np.float32) - 0.5 * (W - 1)) / max(10.0, 0.5 * ap_w)
    ny = (yy.astype(np.float32) - (ap_top + 0.44 * ap_h)) / max(10.0, 0.44 * ap_h)
    abs_theta = np.degrees(np.arctan2(np.abs(nx), -ny))

    # Protect distinct green corner foliage & bright warm sunset clouds/stars (including base layer L00!) in the upper arch band.
    # Determine the dominant upper-arch backdrop first so a green meadow/forest background (e.g. golden_retriever)
    # is NOT mistaken for foreground corner foliage and excluded from ornate inner-arch relief!
    upper_band = ap_raw & (yy <= ap_top + int(0.32 * ap_h)) & (ap_dist_mm <= 12.0)
    ub_area = max(1.0, float(int(upper_band.sum())))
    k_ub_dom = int(np.argmax([int((vis_by_layer[idx_u] & upper_band).sum()) for idx_u in range(len(out))]))
    dom_ub_lab = _layer_lab(k_ub_dom)
    dom_ub_is_green = bool(dom_ub_lab is not None and float(dom_ub_lab[1]) < -6.0)
    green_vis = np.zeros((H, W), dtype=bool)
    warm_vis = np.zeros((H, W), dtype=bool)
    for k in range(len(out)):
        lb = _layer_lab(k)
        if lb is None:
            continue
        if (not dom_ub_is_green) and k >= 1 and float(lb[1]) < -6.0:
            green_vis |= (vis_by_layer[k] & ap_raw)
        if float(lb[0]) >= 52.0 and float(lb[2]) >= 18.0 and (float(lb[1]) >= 8.0 or float(lb[0]) >= 68.0):
            warm_vis |= (vis_by_layer[k] & ap_raw)

    has_distinct_foliage = (
        float((green_vis & upper_band).sum()) / ub_area < 0.60
        and int((green_vis & upper_band).sum()) > 100
    )
    foliage_protect = (
        (cv2.dilate((green_vis & ap_raw).astype(np.uint8), _disk(1.6 * ppm_f)) > 0)
        if has_distinct_foliage
        else np.zeros((H, W), dtype=bool)
    )
    has_distinct_warm = (
        (not dom_ub_is_green)
        and float((warm_vis & upper_band).sum()) / ub_area < 0.60
        and int((warm_vis & upper_band).sum()) > 100
    )
    warm_protect = (
        (cv2.dilate((warm_vis & ap_raw).astype(np.uint8), _disk(1.6 * ppm_f)) > 0)
        if has_distinct_warm
        else np.zeros((H, W), dtype=bool)
    )
    prot_sym = foliage_protect | warm_protect
    prot_sym = prot_sym | np.fliplr(prot_sym)

    prot_rim = prot_sym & ap_raw & (ap_dist_mm <= 9.0) & (yy <= ap_top + int(0.30 * ap_h))
    t_span_clear = 40.0
    if prot_rim.any():
        t_p = float(np.percentile(abs_theta[prot_rim], 5))
        t_span_clear = float(np.clip(t_p + 1.0, 28.0, 40.0))

    min_vis_px = 1000 if min(ap_w, ap_h) >= int(round(90.0 * ppm_f)) else 250
    k_peel_chk = _disk(0.84 * ppm_f)
    sky_probe = ap_raw & (ap_dist_mm <= 11.0) & (abs_theta <= t_span_clear) & (~text_excl_sym) & (~prot_sym)
    sky_probe_area = max(1.0, float(int(sky_probe.sum())))

    def _below_lab(k):
        if colors is not None:
            for j in range(k - 1, -1, -1):
                if int(((out[j] > 0) & sky_probe).sum()) >= max(25, int(0.25 * int(sky_probe.sum()))):
                    lb = _hex_to_lab(colors[j])
                    if lb is not None:
                        return lb
        return _layer_lab(max(0, k - 1))

    # =========================================================================
    # STAGE 1 (DISABLED FOR COLORED ARTWORK — R5#4(a)):
    # Never punch synthetic floating polka-dot arcs into open skies or storm
    # clouds! All colored ornate_interior filigree routes through Stage 2's
    # sculpted, foam-safe pierced architectural mat-frame/bevel border valance.
    # =========================================================================

    # =========================================================================
    # STAGE 2 (PRIMARY): Wide-Anchored, Harmonious, Foam-Safe Inner-Aperture
    # Pierced Architectural Lace Valance hugging the mat-frame bevel lip.
    # Connects strictly inside fm1 (~2.05mm hidden bevel collar on photo_shadowbox
    # -> 0 px overflow outside fm1, 0 yellow sky dots, 100% foliage retention,
    # 0 added FLAT_GLUE!).
    # =========================================================================
    # Identify dominant visible upper-arch sky layer & color
    k_sky = 0
    best_sky_vis = -1
    for idx_s in range(len(out)):
        v_cnt = int((vis_by_layer[idx_s] & sky_probe).sum())
        if v_cnt > best_sky_vis:
            best_sky_vis = v_cnt
            k_sky = idx_s
    sky_lab = _layer_lab(k_sky)

    foliage_sym = (foliage_protect | np.fliplr(foliage_protect)) if has_distinct_foliage else np.zeros((H, W), dtype=bool)
    warm_sym = (warm_protect | np.fliplr(warm_protect)) if has_distinct_warm else np.zeros((H, W), dtype=bool)
    green_vis_orig = (green_vis & ap_raw) if has_distinct_foliage else np.zeros((H, W), dtype=bool)
    warm_vis_orig = (warm_vis & ap_raw) if has_distinct_warm else np.zeros((H, W), dtype=bool)
    # Mirror warm_protect symmetrically on sunset/sky scenes (non-green backdrop) so the upper cornice stays
    # left-right balanced; on sunlit green foliage backdrops keep exact warm_protect so dappled bokeh never pinches flanks.
    lace_excl = text_excl_sym | foliage_sym | (warm_protect if dom_ub_is_green else warm_sym)

    # Prebuild inner-bevel collar windows matched strictly inside MatFrame's inner bevel step fm1 (0 px overflow outside fm1!).
    _, eff_bev_step = resolve_frame_aperture_params(
        H, W, int(pad_px), ppm_f, shape=frame_shape, n_bevel_steps=n_bev, bevel_step_mm=2.2,
    )
    max_bevel_exp = round(max(0.0, float(n_bev) * float(eff_bev_step) - 0.15), 2)
    if max_bevel_exp >= 0.40:
        cand_exps = []
        lo_exp = round(min(2.05, float(eff_bev_step) - 0.15, max_bevel_exp), 2)
        hi_exp = round(min(4.20, max_bevel_exp), 2)
        if lo_exp >= 0.40:
            cand_exps.append(lo_exp)
        if n_bev >= 2 and hi_exp > lo_exp + 0.10 and ((has_distinct_foliage and bool(text_boxes)) or lo_exp < 1.75):
            cand_exps.append(hi_exp)
        ap_bevel_opts = [
            (
                exp_mm,
                _build_exact_aperture_window(
                    H, W, int(pad_px), ppm_f, frame_shape, text_boxes=text_boxes,
                    expand_mm=exp_mm, n_bevel_steps=n_bev, text_margin_mm=text_margin_mm,
                ),
            )
            for exp_mm in cand_exps
        ]
    else:
        ap_bevel_opts = [(0.0, ap_raw)]

    # Rank harmonious architectural inner-bevel filigree candidates k >= 1 (0 grey valances & 0 dark-on-dark smudges!)
    trim_cands = []
    fallback_cands = []
    is_dark_night_sky = bool(sky_lab is not None and float(sky_lab[0]) < 24.0)
    for k_c in range(1, len(out)):
        if k_c == k_sky:
            continue
        mk_c = out[k_c] > 0
        # Skip layers already dominating the open upper-arch sky
        if float((mk_c & sky_probe).sum()) / sky_probe_area >= 0.50:
            continue
        lab_c = _layer_lab(k_c)
        f_ok = _is_foam_cantilever_safe(mk_c, out[k_c - 1] > 0, ppm_f)
        c_sc = _trim_color_score(lab_c, sky_lab)
        if c_sc is not None:
            is_ideal = 1 if (
                lab_c is not None
                and (
                    (is_dark_night_sky and float(lab_c[0]) >= 78.0 and float(np.hypot(float(lab_c[1]), float(lab_c[2]))) <= 24.0)
                    or ((not is_dark_night_sky) and float(lab_c[0]) <= 35.0)
                )
            ) else 0
            trim_cands.append(((1 if f_ok else 0), is_ideal, c_sc - 0.03 * float(k_c), k_c))
        elif lab_c is not None and sky_lab is not None:
            L_c, a_c, b_c = float(lab_c[0]), float(lab_c[1]), float(lab_c[2])
            c_c = float(np.hypot(a_c, b_c))
            # Never fall back to dark-on-dark mud on night sky, clashing green, mid/light neutral grey, or vivid warm over cool dark sky
            if is_dark_night_sky and abs(L_c - float(sky_lab[0])) < 18.0:
                continue
            if a_c < -6.0 and float(sky_lab[1]) > -4.0:
                continue
            if L_c > 42.0 and L_c < 78.0 and c_c < 14.0:
                continue
            if L_c > 42.0 and c_c > 22.0 and float(sky_lab[2]) < 0.0 and float(sky_lab[0]) < 35.0:
                continue
            de_fb = float(np.linalg.norm(lab_c - sky_lab))
            if de_fb >= 8.0 and (L_c <= 72.0 or (is_dark_night_sky and L_c >= 78.0 and c_c <= 24.0)):
                fallback_cands.append(((1 if f_ok else 0), 0, -0.05 * abs(L_c - (88.0 if is_dark_night_sky else 18.0)) - 0.03 * float(k_c), k_c))
    trim_cands.sort(reverse=True)
    fallback_cands.sort(reverse=True)
    trim_cands.extend(fallback_cands)

    for _f_rank, _deep_r, _c_sc, k in trim_cands:
        mk = out[k] > 0
        occ_k = occ_above_by_layer[k]
        if is_dark_night_sky:
            # Keep light Cream Parchment valances delicately scaled over dark starry night skies (preserves open sky & dE!)
            t_cands = [34.0, 38.0, 42.0]
        elif has_distinct_foliage:
            if str(frame_shape).strip().lower() == "oval":
                t_cands = [58.0, 52.0, float(np.clip(t_span_clear + 10.0, 38.0, 50.0)), 44.0]
            else:
                t_cands = [float(np.clip(t_span_clear + 10.0, 38.0, 50.0)), 44.0, 38.0]
        else:
            t_cands = [44.0, 50.0, 38.0, 56.0]

        # Precompute baseline topology, ring-pinch merges, & foam stability for layers 1..k
        base_cc_map = {}
        base_open_cc_map = {}
        base_merge_map = {}
        base_foam_map = {}
        for j in range(1, k + 1):
            mj = out[j] > 0
            base_cc_map[j] = cv2.connectedComponents(mj.astype(np.uint8), connectivity=8)[0]
            base_open_cc_map[j] = cv2.connectedComponents(
                cv2.morphologyEx(mj.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                connectivity=8,
            )[0]
            base_merge_map[j] = _count_bg_void_merges(mj, ppm_f, min_neck_mm=1.20)
            base_foam_map[j] = _is_foam_cantilever_safe(mj, out[j - 1] > 0, ppm_f)

        # Decide which layers below k punch pierced valance eyelets:
        # 1) Never expose harsh yellow (L*>62, b*>42) or green foliage through dark-sky valance eyelets!
        # 2) R5#5: When sky/cloud layer k_sky is cool or overcast (b*_sky <= 4.0), NEVER pierce down to
        #    ANY warm-toned deeper backing sheet (Apricot/Peach/Gold/Yellow: b* > 12.0 or a* > 8.0)!
        # 3) If a bright Cream/Ivory valance (L*>=78) sits directly over a deep dark neutral shadow backing
        #    (L*<=22, chroma<=18, e.g. Dark Chocolate behind Cream Parchment), keep backing sheets solid behind
        #    the eyelets (0 wasted cut loops on intermediate layers, crisp dark shadow lace contrast!).
        # 4) Otherwise, when k_sky >= 1 sits over a harmonious deeper backing sheet j_back, pierce strictly inside eyelets.
        lab_k = _layer_lab(k)
        lab_km1 = _layer_lab(k - 1) if k >= 1 else None
        dark_shadow_backing = bool(
            lab_k is not None
            and lab_km1 is not None
            and float(lab_k[0]) >= 78.0
            and float(lab_km1[0]) <= 22.0
            and float(np.hypot(float(lab_km1[1]), float(lab_km1[2]))) <= 18.0
        )
        sky_is_cool = bool(sky_lab is not None and float(sky_lab[2]) <= 4.0)
        punch_void_layers = {k}
        if not dark_shadow_backing:
            for j in range(k - 1, k_sky, -1):
                lab_j = _layer_lab(j)
                if sky_is_cool and lab_j is not None and (float(lab_j[2]) > 12.0 or float(lab_j[1]) > 8.0):
                    punch_void_layers.add(j)
                    continue
                if _recessed_lace_color_score(lab_j, lab_k) is not None:
                    break
                punch_void_layers.add(j)
            if k > k_sky >= 1 and lab_k is not None:
                deep_back = -1
                for jb in range(k_sky - 1, -1, -1):
                    lb_b = _layer_lab(jb)
                    if lb_b is None:
                        continue
                    if float(lb_b[0]) > 62.0 and float(lb_b[2]) > 42.0:
                        continue
                    if sky_is_cool and (float(lb_b[2]) > 12.0 or float(lb_b[1]) > 8.0):
                        continue
                    if float(lb_b[1]) < -8.0 and float(lab_k[1]) > -4.0:
                        continue
                    if (
                        float(np.linalg.norm(lb_b - lab_k)) >= 18.0
                        and (sky_lab is None or float(np.linalg.norm(lb_b - sky_lab)) >= 8.0)
                        and all(
                            int(((out[jp] > 0) & sky_probe).sum()) >= int(0.80 * sky_probe_area)
                            for jp in range(jb + 1, k_sky + 1)
                        )
                    ):
                        deep_back = jb
                        break
                if deep_back >= 0:
                    for jp in range(deep_back + 1, k + 1):
                        punch_void_layers.add(jp)

        bev_list = [ap_bevel_opts[0]] if k == 1 else ap_bevel_opts
        # Try clean clasp-free valance across ALL bevel widths FIRST so visible mid-flank ear tabs
        # never appear next to props/lanterns when a hidden wider bevel collar (hi_exp) stabilizes cleanly!
        clasp_pass_list = (False,) if k == 1 else (False, True)
        for allow_clasp in clasp_pass_list:
            for exp_mm, ap_bevel1 in bev_list:
                bevel_ring = ap_bevel1 & (~ap_raw)
                is_wide_3bev = bool(has_distinct_foliage and bool(text_boxes) and float(exp_mm) >= 2.75)
                yt_k = np.where(mk & bevel_ring)[0]
                y_conn_bot = int(yt_k.min()) + int(round(8.0 * ppm_f)) if len(yt_k) else ap_bot
                if k > 1 and is_wide_3bev:
                    # Weld BOTH left and right collar legs cleanly down to each side's first mk contact
                    # so asymmetric foreground splits never leave one side leg dangling above mk!
                    yt_l = np.where(mk & bevel_ring & (xx < W // 2))[0]
                    yt_r = np.where(mk & bevel_ring & (xx >= W // 2))[0]
                    y_conn_l = int(yt_l.min()) + int(round(8.0 * ppm_f)) if len(yt_l) else y_conn_bot
                    y_conn_r = int(yt_r.min()) + int(round(8.0 * ppm_f)) if len(yt_r) else y_conn_bot
                    y_side_ok = ((xx < W // 2) & (yy <= y_conn_l)) | ((xx >= W // 2) & (yy <= y_conn_r))
                    y_conn_bot = max(y_conn_l, y_conn_r)
                    collar_k = bevel_ring & y_side_ok
                else:
                    y_side_ok = yy <= y_conn_bot
                    collar_k = bevel_ring & y_side_ok if k > 1 else np.zeros((H, W), dtype=bool)
                if k > 1 and not (mk & collar_k).any():
                    continue
                # Deep-stack scalloped collar bloat guard: never clone a high-curvature scalloped collar > 50% down
                # the canvas across >= 6 hidden intermediate sheets (adds +65KB/+1.6m cut bloat on ornate scalloped frames).
                if (
                    str(frame_shape).strip().lower() == "scalloped"
                    and (k - k_sky) >= 6
                    and y_conn_bot > ap_top + int(0.50 * ap_h)
                ):
                    continue
                # On scalloped frames, 2.15mm radial offset can pinch slightly <1.68mm right at inward scallop cusps;
                # reinforce pinched collar necks with a tiny <=0.65mm lip strictly outside green foliage (0 px eval2 & 100% fol!).
                if k > 1 and str(frame_shape).strip().lower() == "scalloped":
                    c_op = cv2.morphologyEx(collar_k.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                    if cv2.connectedComponents(c_op.astype(np.uint8), connectivity=8)[0] > 2:
                        cusp_lip = ap_raw & (ap_dist_mm <= 0.65) & y_side_ok & (~text_excl_sym) & (~green_vis_orig) & (~warm_vis_orig)
                        cusp_lip = cusp_lip | np.fliplr(cusp_lip)
                        collar_k = collar_k | (cusp_lip & (~green_vis_orig) & (~warm_vis_orig))

                pier_in = max(2.25, 5.05 - float(exp_mm)) if is_wide_3bev else max(2.88, 5.04 - float(exp_mm))
                min_vis_stage2 = min(min_vis_px, 450) if has_distinct_warm else min_vis_px
                for t_try in t_cands:
                    lace = _build_foam_safe_rim_lace(
                        ap_raw, ap_dist_mm, ppm_f, style, lace_excl, t_span=t_try, pier_in_mm=pier_in,
                    )
                    if lace is None:
                        continue
                    add_net = lace["net"] & ap_raw & (~lace_excl)
                    add_pos_clean = lace["pos"] & ap_raw & (~lace_excl)
                    if int((add_net & (~occ_k)).sum()) < min_vis_stage2:
                        continue
                    if k == 1:
                        add_full = add_net
                        add_back = add_net
                    else:
                        weld_zone = (cv2.dilate(add_net.astype(np.uint8), _disk(0.65 * ppm_f)) > 0) & bevel_ring & (~text_excl_sym)
                        side_clasp = np.zeros((H, W), dtype=bool)
                        if (
                            allow_clasp
                            and str(frame_shape).strip().lower() in ("oval", "arch", "scalloped")
                            and float(exp_mm) < 4.50
                            and y_conn_bot > ap_top + int(0.55 * ap_h)
                        ):
                            clasp_w = max(2.40, min(3.15, 6.10 - float(exp_mm)))
                            clasp_excl = text_excl_sym | foliage_sym | (warm_vis_orig | np.fliplr(warm_vis_orig))
                            open_flank = ap_raw & (ap_dist_mm <= clasp_w) & y_side_ok & (~clasp_excl)
                            cand_ov = open_flank | collar_k
                            edt_c_mm = np.maximum(
                                0.0,
                                ndimage.distance_transform_edt(np.pad(cand_ov, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
                            ) / ppm_f
                            ds_c = 4
                            h_dsc, w_dsc = max(32, H // ds_c), max(32, W // ds_c)
                            sd_c_ds = cv2.resize((edt_c_mm >= 1.87).astype(np.float32), (w_dsc, h_dsc), interpolation=cv2.INTER_AREA) >= 0.85
                            y_lo_c = ap_top + int(0.24 * ap_h)
                            y_hi_c = min(y_conn_bot - int(round(6.0 * ppm_f)), ap_bot - int(round(8.0 * ppm_f)))
                            half_h_c = max(14, int(round(8.0 * ppm_f)))
                            y_ideal = 0.5 * float(y_lo_c + y_hi_c)
                            ys_sd, _ = np.where(sd_c_ds)
                            cand_ys = np.unique(np.clip((ys_sd * ds_c + ds_c // 2), y_lo_c, y_hi_c))
                            best_yc, best_dist = -1, 1e9
                            for yc_try in cand_ys:
                                if not (y_lo_c <= int(yc_try) <= y_hi_c):
                                    continue
                                sy_d = min(h_dsc - 1, max(0, int(yc_try) // ds_c))
                                if not (sd_c_ds[sy_d, :w_dsc // 2].any() and sd_c_ds[sy_d, w_dsc // 2:].any()):
                                    continue
                                d_id = abs(float(yc_try) - y_ideal)
                                if d_id < best_dist:
                                    best_dist, best_yc = d_id, int(yc_try)
                            if best_yc >= 0:
                                clasp_band = (np.abs(yy - best_yc) <= half_h_c) & y_side_ok
                                side_clasp = open_flank & clasp_band
                                side_clasp = cv2.morphologyEx(
                                    side_clasp.astype(np.uint8), cv2.MORPH_OPEN, _disk(0.50 * ppm_f),
                                    borderType=cv2.BORDER_CONSTANT, borderValue=0,
                                ) > 0
                            if not side_clasp.any():
                                continue
                        add_solid_struct = add_pos_clean | side_clasp | collar_k | weld_zone
                        add_full = add_net | side_clasp | collar_k | weld_zone
                        add_back = add_solid_struct

                    # R12#2 ring-pinch guard: build pre-void solid target sheets for every j in 1..k first,
                    # then filter individual symmetric void pairs so EVERY committed void stays >= 1.50 mm
                    # clear of ALL existing background voids (+ exterior edge) on EVERY pierced sheet j!
                    mod_zone = (cv2.dilate(add_full.astype(np.uint8), _disk(1.6 * ppm_f)) > 0) & ap_bevel1 & (~green_vis_orig) & (~warm_vis_orig) & (~text_excl_sym)
                    k_junc_cl = _disk(1.05 * ppm_f)
                    solid_map = {}
                    for j in range(1, k + 1):
                        mj = out[j] > 0
                        if j <= k_sky and j != k:
                            sj = mj.copy()
                        elif j == 1 and k == 1:
                            sj = np.where(ap_raw, mj | add_pos_clean, mj)
                        else:
                            sj = np.where(ap_bevel1, mj | add_back, mj)
                            junc_cl = cv2.morphologyEx(sj.astype(np.uint8), cv2.MORPH_CLOSE, k_junc_cl, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                            sj = np.where(mod_zone & bevel_ring, junc_cl, sj)
                        solid_map[j] = sj

                    pierced_targets = [solid_map[j] for j in sorted(punch_void_layers) if j in solid_map]
                    safe_voids = _filter_voids_ring_pinch_safe(
                        lace["voids"], pierced_targets, ppm_f, min_clear_mm=1.50, min_voids=3,
                    )
                    # Never emit a heavy solid unpierced bright hanging apron over a dark night sky!
                    if (
                        is_dark_night_sky
                        or (lab_k is not None and sky_lab is not None and (float(lab_k[0]) - float(sky_lab[0])) >= 45.0)
                    ) and not safe_voids.any():
                        continue

                    cand_map = {}
                    valid_stack = True
                    for j in range(1, k + 1):
                        cj = solid_map[j].copy()
                        if safe_voids.any() and (j in punch_void_layers):
                            cj_v = np.where(ap_raw, cj & (~safe_voids), cj)
                            if (
                                cv2.connectedComponents(cj_v.astype(np.uint8), connectivity=8)[0] <= base_cc_map[j]
                                and cv2.connectedComponents(
                                    cv2.morphologyEx(cj_v.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                                    connectivity=8,
                                )[0] <= base_open_cc_map[j]
                                and _count_bg_void_merges(cj_v, ppm_f, min_neck_mm=1.20) <= base_merge_map[j]
                            ):
                                cj = cj_v
                            elif j == k:
                                # Keep consistent void geometry on the visible valance; never silently leave half-punched holes
                                valid_stack = False
                                break
                        if cv2.connectedComponents(cj.astype(np.uint8), connectivity=8)[0] > base_cc_map[j]:
                            valid_stack = False
                            break
                        if (
                            cv2.connectedComponents(
                                cv2.morphologyEx(cj.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                                connectivity=8,
                            )[0] > base_open_cc_map[j]
                        ):
                            valid_stack = False
                            break
                        if _count_bg_void_merges(cj, ppm_f, min_neck_mm=1.20) > base_merge_map[j]:
                            valid_stack = False
                            break
                        cand_map[j] = cj

                    if not valid_stack:
                        continue

                    # R5#5 / R5#4(2): When upper sky piercing on a symmetric oval aperture was blocked to protect
                    # cool/overcast clouds from warm backing polka dots, carve a matching tonal lower-oval counter-crest
                    # into sheet k ONLY where sheet k already spans the lower rim over harmonious tonal k-1 (>=2.0mm
                    # clear of all existing voids/slits/upper layers) so both oval arcs form a balanced cool-tonal lattice!
                    existing_pierced_px = sum(
                        int(((out[j] > 0) & (~cand_map[j]) & ap_raw).sum()) for j in cand_map
                    )
                    if (
                        str(frame_shape).strip().lower() == "oval"
                        and existing_pierced_px < 500
                        and k >= 2
                        and _recessed_lace_color_score(lab_km1, lab_k) is not None
                    ):
                        ck_cur = cand_map[k]
                        below_cur = cand_map[k - 1] if (k - 1) in cand_map else (out[k - 1] > 0)
                        d_ck_mm = ndimage.distance_transform_edt(np.pad(ck_cur, 1, constant_values=False))[1:-1, 1:-1] / ppm_f
                        d_bk_mm = ndimage.distance_transform_edt(np.pad(below_cur, 1, constant_values=False))[1:-1, 1:-1] / ppm_f
                        # Keep >= 3.5 mm clear of ALL interior artwork voids/slits so counter-crest motifs hug ONLY
                        # unobstructed outer frame shoulders (never squeezing between horizontal water reflection slits!)
                        int_voids_k = (~ck_cur) & ap_raw
                        d_slit_mm = ndimage.distance_transform_edt(~int_voids_k) / ppm_f
                        safe_lower = (
                            mk
                            & (~occ_k)
                            & below_cur
                            & ap_raw
                            & (ap_dist_mm >= 1.8)
                            & (ap_dist_mm <= 7.0)
                            & (d_ck_mm >= 1.65)
                            & (d_slit_mm >= 3.50)
                            & (d_bk_mm >= 0.50)
                            & (~text_excl_sym)
                            & (~green_vis_orig)
                            & (~warm_vis_orig)
                            & (yy >= ap_bot - int(0.45 * ap_h))
                        )
                        lo_voids = _carve_lower_oval_counter_crest(ap_raw, ap_dist_mm, ppm_f, style, safe_lower, min_voids=3)
                        if lo_voids.any():
                            lo_voids = _filter_voids_ring_pinch_safe(lo_voids, [ck_cur], ppm_f, min_clear_mm=1.60, min_voids=3)
                        if lo_voids.any():
                            ck_lo = np.where(ap_raw, ck_cur & (~lo_voids), ck_cur)
                            if (
                                cv2.connectedComponents(ck_lo.astype(np.uint8), connectivity=8)[0] <= base_cc_map[k]
                                and cv2.connectedComponents(
                                    cv2.morphologyEx(ck_lo.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                                    connectivity=8,
                                )[0] <= base_open_cc_map[k]
                                and _count_bg_void_merges(ck_lo, ppm_f, min_neck_mm=1.20) <= base_merge_map[k]
                                and (not base_foam_map[k] or _is_foam_cantilever_safe(ck_lo, below_cur, ppm_f))
                            ):
                                cand_map[k] = ck_lo

                    # Check adjacent non-duplication, zero added FLAT_GLUE, 100% foliage retention, and >= min_vis_px visible relief
                    for j in range(1, k + 1):
                        cj = cand_map[j]
                        below_j = cand_map[j - 1] if (j - 1) in cand_map else (out[j - 1] > 0)
                        if not np.any(cj ^ below_j):
                            valid_stack = False
                            break
                        if j + 1 < len(out):
                            above_j = cand_map[j + 1] if (j + 1) in cand_map else (out[j + 1] > 0)
                            if not np.any(cj ^ above_j):
                                valid_stack = False
                                break
                        if base_foam_map[j] and not _is_foam_cantilever_safe(cj, below_j, ppm_f):
                            valid_stack = False
                            break
                    if not valid_stack:
                        continue

                    # Verify exact visible diff inside ap_raw and 100% foliage + warm sunset cloud retention
                    vis_diff_px = int(((cand_map[k] ^ mk) & ap_raw & (~occ_k)).sum())
                    if vis_diff_px < min_vis_stage2:
                        continue
                    if has_distinct_foliage and green_vis_orig.any():
                        cov_green = False
                        for j, cj in cand_map.items():
                            if ((cj ^ (out[j] > 0)) & green_vis_orig).any():
                                cov_green = True
                                break
                        if cov_green:
                            continue
                    if has_distinct_warm and warm_vis_orig.any():
                        cov_warm = False
                        for j, cj in cand_map.items():
                            if ((cj ^ (out[j] > 0)) & warm_vis_orig).any():
                                cov_warm = True
                                break
                        if cov_warm:
                            continue

                    for j, cj in cand_map.items():
                        out[j] = cj
                    return out

    # =========================================================================
    # STAGE 2b (DARK-SKY RECESS FALLBACK — R11#1): When Stage 2 cannot place a
    # top valance without deep-stack bloat (e.g. 14L scalloped frames), carve
    # peel-safe ornate relief directly into the dark-sky sheet k_sky over a
    # contrasting non-green backing sheet k_sky - 1.
    # =========================================================================
    if k_sky >= 1 and colors is not None and is_dark_night_sky:
        lab_below_sky = _layer_lab(k_sky - 1)
        if (
            lab_below_sky is not None
            and float(lab_below_sky[1]) >= -6.0
            and float(np.linalg.norm(lab_below_sky - sky_lab)) >= 25.0
        ):
            mk_sky = out[k_sky] > 0
            occ_sky = occ_above_by_layer[k_sky]
            avail_sky = mk_sky & (~occ_sky) & ap_raw & (~text_excl_sym)
            safe_sky = cv2.erode(avail_sky.astype(np.uint8), _disk(2.0 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            safe_sky &= np.fliplr(safe_sky)
            if int(safe_sky.sum()) >= 2000:
                cut_sky = _build_recessed_lace_cutouts(
                    ap_raw, ap_dist_mm, ppm_f, style, safe_sky, min_web_mm=1.80, target_px=3600, max_theta_deg=60.0,
                )
                if cut_sky is not None and int((cut_sky & (~occ_sky) & ap_raw).sum()) >= 2000:
                    cand_sky = np.where(ap_raw, mk_sky & (~cut_sky), mk_sky)
                    base_cc_s = cv2.connectedComponents(mk_sky.astype(np.uint8), connectivity=8)[0]
                    base_op_s = cv2.connectedComponents(
                        cv2.morphologyEx(mk_sky.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                        connectivity=8,
                    )[0]
                    base_mg_s = _count_bg_void_merges(mk_sky, ppm_f, min_neck_mm=1.20)
                    if _count_bg_void_merges(cand_sky, ppm_f, min_neck_mm=1.20) > base_mg_s:
                        # Prune any symmetric cutout pair that causes a ring-pinch merge
                        n_cs, cc_cs, st_cs, _ = cv2.connectedComponentsWithStats(cut_sky.astype(np.uint8), connectivity=8)
                        pruned_cs = np.zeros_like(cut_sky)
                        vis_cs = set()
                        for ci_s in range(1, n_cs):
                            if ci_s in vis_cs or int(st_cs[ci_s, cv2.CC_STAT_AREA]) < 12:
                                continue
                            p_s = (cc_cs == ci_s) | np.fliplr(cc_cs == ci_s)
                            for cj_s in np.unique(cc_cs[p_s]):
                                if cj_s > 0:
                                    vis_cs.add(int(cj_s))
                            trial_cs = pruned_cs | p_s
                            trial_mk = np.where(ap_raw, mk_sky & (~trial_cs), mk_sky)
                            if _count_bg_void_merges(trial_mk, ppm_f, min_neck_mm=1.20) <= base_mg_s:
                                pruned_cs = trial_cs
                        cut_sky = pruned_cs
                        cand_sky = np.where(ap_raw, mk_sky & (~cut_sky), mk_sky)
                    if (
                        int((cut_sky & (~occ_sky) & ap_raw).sum()) >= 2000
                        and cv2.connectedComponents(cand_sky.astype(np.uint8), connectivity=8)[0] <= base_cc_s
                        and cv2.connectedComponents(
                            cv2.morphologyEx(cand_sky.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                            connectivity=8,
                        )[0] <= base_op_s
                        and _count_bg_void_merges(cand_sky, ppm_f, min_neck_mm=1.20) <= base_mg_s
                        and np.any(cand_sky ^ (out[k_sky - 1] > 0))
                        and (k_sky + 1 >= len(out) or np.any(cand_sky ^ (out[k_sky + 1] > 0)))
                    ):
                        out[k_sky] = cand_sky
                        return out

    # =========================================================================
    # STAGE 3 (FALLBACK FOR SYNTHETIC / UNCOLORED STACKS): Clean recessed lace
    # =========================================================================
    if colors is None:
        for k in range(len(out) - 1, 0, -1):
            mk = out[k] > 0
            occ_k = occ_above_by_layer[k]
            avail = mk & (~occ_k) & ap_raw & (~text_excl_sym)
            safe_pierce = cv2.erode(avail.astype(np.uint8), _disk(1.8 * ppm_f), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            safe_pierce &= np.fliplr(safe_pierce)
            cutouts = _build_recessed_lace_cutouts(ap_raw, ap_dist_mm, ppm_f, style, safe_pierce, max_theta_deg=40.0)
            if cutouts is None:
                continue
            cand = np.where(ap_raw, mk & (~cutouts), mk)
            base_cc = cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)[0]
            if cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] > base_cc:
                continue
            base_open_cc = cv2.connectedComponents(
                cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                connectivity=8,
            )[0]
            if (
                cv2.connectedComponents(
                    cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_OPEN, k_peel_chk, borderType=cv2.BORDER_CONSTANT, borderValue=0),
                    connectivity=8,
                )[0] > base_open_cc
            ):
                continue
            if np.any(cand ^ (out[k - 1] > 0)):
                out[k] = cand
                return out

    return out
