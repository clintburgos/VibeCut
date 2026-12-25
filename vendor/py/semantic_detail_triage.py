"""Classify source regions into Class-A backlit apertures with peel-safe mullions and Class-B reflective water basins."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np
from scipy import ndimage
from scipy.interpolate import CubicSpline


def _parse_rgb_tuple(color: Any) -> Tuple[int, int, int]:
    """Parse hex color string or RGB 3-sequence into an (R, G, B) uint8 tuple."""
    if isinstance(color, str):
        h = color.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    return (int(color[0]), int(color[1]), int(color[2]))


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 true CIELAB (L* in [0, 100], a*/b* centered at 0)."""
    lab = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= (100.0 / 255.0)
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def _color_to_lab(color: Any) -> np.ndarray:
    """Convert hex color string or RGB 3-sequence to float32 true CIELAB."""
    r, g, b = _parse_rgb_tuple(color)
    arr = np.array([[[r, g, b]]], dtype=np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2LAB)[0, 0].astype(np.float32)
    lab[0] *= (100.0 / 255.0)
    lab[1] -= 128.0
    lab[2] -= 128.0
    return lab


def _disk_kernel(radius_px: float) -> np.ndarray:
    """Return an elliptical morphological kernel with integer radius >= 1."""
    r = max(1, int(round(radius_px)))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _padded_edt(mask_bool: np.ndarray) -> np.ndarray:
    """Compute exact L2 Euclidean distance transform treating image borders as outside."""
    u8 = np.pad(np.asarray(mask_bool, dtype=np.uint8), 1, mode="constant", constant_values=0)
    return cv2.distanceTransform(u8, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _is_peel_safe_single_cc(
    mask_bool: np.ndarray,
    ppm: float,
    k_open_peel: np.ndarray,
    check_edt: bool = True,
) -> bool:
    """Verify single-CC topology and zero peel-neck fractures under morphological opening and optional exact EDT."""
    u8 = np.asarray(mask_bool, dtype=np.uint8)
    if not u8.any():
        return False
    if cv2.connectedComponents(u8, connectivity=8)[0] != 2:
        return False
    if cv2.connectedComponents(cv2.morphologyEx(u8, cv2.MORPH_OPEN, k_open_peel), connectivity=8)[0] != 2:
        return False
    if check_edt:
        dist = _padded_edt(mask_bool)
        er_safe = (dist >= (0.59 * float(ppm) + 0.5)).astype(np.uint8)
        if cv2.connectedComponents(er_safe, connectivity=8)[0] != 2:
            return False
    return True


def _detect_bilateral_eye_face_mask(
    lab: np.ndarray,
    ppm: float,
    cy_shift: float = 0.28,
    rx_scale: float = 1.35,
    ry_scale: float = 1.50,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (face_hull_mask, eye_dots_mask) for isolated bilateral dark eye pairs on smooth face patches."""
    H, W = lab.shape[:2]
    L = lab[..., 0]
    ppm_f = max(float(ppm), 1e-3)
    ppm2 = ppm_f * ppm_f

    dark = (L < 32.0).astype(np.uint8)
    n_cc, cc, st, cent = cv2.connectedComponentsWithStats(dark, connectivity=8)
    k_ring = _disk_kernel(max(1.5, 1.4 * ppm_f))

    eye_cands: List[Tuple[float, float, float, int]] = []
    for cid in range(1, n_cc):
        area_mm2 = float(st[cid, cv2.CC_STAT_AREA]) / ppm2
        if not (0.18 <= area_mm2 <= 28.0):
            continue
        x0, y0, cw, ch = (
            int(st[cid, cv2.CC_STAT_LEFT]),
            int(st[cid, cv2.CC_STAT_TOP]),
            int(st[cid, cv2.CC_STAT_WIDTH]),
            int(st[cid, cv2.CC_STAT_HEIGHT]),
        )
        if max(cw, ch) / max(float(min(cw, ch)), 1.0) > 3.5:
            continue
        pad = max(3, int(round(2.5 * ppm_f)))
        rx1, ry1 = max(0, x0 - pad), max(0, y0 - pad)
        rx2, ry2 = min(W, x0 + cw + pad), min(H, y0 + ch + pad)
        sub = cc[ry1:ry2, rx1:rx2] == cid
        cnts_e, _ = cv2.findContours(sub.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts_e:
            continue
        ce = max(cnts_e, key=cv2.contourArea)
        if float(cv2.contourArea(ce)) / max(float(cv2.contourArea(cv2.convexHull(ce))), 1.0) < 0.45:
            continue
        ring = (cv2.dilate(sub.astype(np.uint8), k_ring) > 0) & (~sub)
        if not ring.any():
            continue
        L_sub = L[ry1:ry2, rx1:rx2]
        if (
            float(L_sub[ring].mean()) - float(L_sub[sub].mean()) >= 22.0
            and float((L_sub[ring] >= 46.0).mean()) >= 0.55
            and float(L_sub[ring].std()) <= 16.0
        ):
            eye_cands.append((float(cent[cid, 0]), float(cent[cid, 1]), area_mm2, cid))

    face_mask = np.zeros((H, W), dtype=np.uint8)
    eye_dots = np.zeros((H, W), dtype=bool)
    min_dx, max_dx = 2.6 * ppm_f, 38.0 * ppm_f
    a_ch, b_ch = lab[..., 1], lab[..., 2]
    for i, (x1, y1, a1, c1) in enumerate(eye_cands):
        for x2, y2, a2, c2 in eye_cands[i + 1 :]:
            dx, dy = abs(x2 - x1), abs(y2 - y1)
            if not (min_dx <= dx <= max_dx) or dy > 0.30 * dx:
                continue
            if max(a1, a2) / max(min(a1, a2), 1e-4) > 2.8:
                continue
            eye_d_px = math.sqrt(0.5 * (a1 + a2) * ppm2)
            if not (0.08 * dx <= eye_d_px <= 0.45 * dx):
                continue
            mx, my = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            bx1 = max(0, int(round(min(x1, x2) + 0.15 * dx)))
            bx2 = min(W, int(round(max(x1, x2) - 0.15 * dx)) + 1)
            by1 = max(0, int(round(my - 0.20 * dx)))
            by2 = min(H, int(round(my + 0.20 * dx)) + 1)
            bridge = L[by1:by2, bx1:bx2]
            if bridge.size < 4 or float((bridge >= 46.0).mean()) < 0.70 or float(bridge.std()) > 13.0:
                continue
            ab_std_b = math.hypot(float(a_ch[by1:by2, bx1:bx2].std()), float(b_ch[by1:by2, bx1:bx2].std()))
            if ab_std_b > 22.0 or float(a_ch[by1:by2, bx1:bx2].mean()) < -6.0:
                continue
            nx1, nx2 = max(0, int(round(mx - 1.4 * dx))), min(W, int(round(mx + 1.4 * dx)))
            ny1, ny2 = max(0, int(round(my - 1.1 * dx))), min(H, int(round(my + 1.6 * dx)))
            if sum(1 for ex, ey, _ea, _ec in eye_cands if nx1 <= ex <= nx2 and ny1 <= ey <= ny2) > 5:
                continue
            eye_dots |= (cc == c1) | (cc == c2)
            cv2.ellipse(
                face_mask,
                (int(round(mx)), int(round(my + cy_shift * dx))),
                (max(4, int(round(rx_scale * dx))), max(4, int(round(ry_scale * dx)))),
                0.0, 0, 360, 1, -1,
            )

    return face_mask > 0, eye_dots


def _rasterize_pen_paths(
    shape_hw: Tuple[int, int],
    pen_draw_paths: Optional[Iterable[Any]],
    ppm: float,
) -> np.ndarray:
    """Rasterize canonical pen_draw_paths (polylines_px, polylines_mm, legacy polylines/paths/points, bbox_px, or mask)."""
    H, W = shape_hw
    mask = np.zeros((H, W), dtype=np.uint8)
    if not pen_draw_paths:
        return mask > 0
    ppm_f = max(float(ppm), 1e-3)
    thick = max(2, int(round(1.0 * ppm_f)))
    for item in pen_draw_paths:
        if isinstance(item, np.ndarray) and item.shape == (H, W):
            mask |= item.astype(np.uint8)
            continue
        if not isinstance(item, dict):
            continue
        if "mask" in item and isinstance(item["mask"], np.ndarray) and item["mask"].shape == (H, W):
            mask |= item["mask"].astype(np.uint8)
        if "bbox_px" in item and item["bbox_px"] is not None and len(item["bbox_px"]) >= 4:
            x1, y1, x2, y2 = [int(round(v)) for v in item["bbox_px"][:4]]
            mask[max(0, y1) : min(H, y2), max(0, x1) : min(W, x2)] = 1
        # Canonical pixel polylines first, then canonical mm polylines (scaled by ppm), then legacy fallback keys
        px_polys = item.get("polylines_px")
        mm_polys = item.get("polylines_mm")
        if px_polys:
            for poly in px_polys:
                pts = np.asarray(poly, dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                    cv2.polylines(mask, [np.rint(pts[:, :2]).astype(np.int32)], False, 1, thickness=thick)
        elif mm_polys:
            for poly in mm_polys:
                pts = np.asarray(poly, dtype=np.float32) * ppm_f
                if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                    cv2.polylines(mask, [np.rint(pts[:, :2]).astype(np.int32)], False, 1, thickness=thick)
        else:
            legacy_polys = item.get("polylines") or item.get("paths") or ([] if "points" not in item else [item["points"]])
            for poly in legacy_polys:
                pts = np.asarray(poly, dtype=np.float32)
                if pts.ndim == 2 and pts.shape[0] >= 2 and pts.shape[1] >= 2:
                    cv2.polylines(mask, [np.rint(pts[:, :2]).astype(np.int32)], False, 1, thickness=thick)
    return mask > 0


def _rasterize_text_boxes(shape_hw: Tuple[int, int], text_boxes: Optional[Iterable[Any]], pad_px: int = 0) -> np.ndarray:
    """Rasterize OCR text_boxes (dicts with bbox_px or 4-tuples) into a boolean mask."""
    H, W = shape_hw
    mask = np.zeros((H, W), dtype=bool)
    if not text_boxes:
        return mask
    for tb in text_boxes:
        box = tb.get("bbox_px") if isinstance(tb, dict) else tb
        if not box or len(box) < 4:
            continue
        x1 = max(0, int(round(box[0])) - pad_px)
        y1 = max(0, int(round(box[1])) - pad_px)
        x2 = min(W, int(round(box[2])) + pad_px)
        y2 = min(H, int(round(box[3])) + pad_px)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = True
    return mask


def _contour_rectilinearity(mask_bool: np.ndarray, ppm: float) -> float:
    """Fraction of exterior contour tangents aligned within +-8 deg of minAreaRect axes."""
    cnts, _ = cv2.findContours(mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0
    cnt = max(cnts, key=cv2.contourArea)
    pts = cnt[:, 0, :].astype(np.float32)
    if len(pts) < 12:
        return 0.0
    rect_angle = float(cv2.minAreaRect(cnt)[2]) % 90.0
    step = max(2, int(round(1.0 * ppm)))
    p_prev = np.roll(pts, step, axis=0)
    p_next = np.roll(pts, -step, axis=0)
    dv = p_next - p_prev
    mag = np.hypot(dv[:, 0], dv[:, 1])
    valid = mag > 1e-4
    if not valid.any():
        return 0.0
    ang = np.degrees(np.arctan2(dv[valid, 1], dv[valid, 0])) % 90.0
    diff = np.abs(ang - rect_angle)
    diff = np.minimum(diff, 90.0 - diff)
    return float((diff <= 8.0).mean())


def _extract_wall_to_wall_mullions(
    aperture_crop: np.ndarray,
    dark_crop: np.ndarray,
    L_crop: np.ndarray,
    L_pane: float,
    ppm: float,
    rect_angle_deg: float,
    min_mullion_mm: float = 1.45,
    min_subpane_diam_mm: float = 2.2,
    min_subpane_area_mm2: float = 6.0,
) -> Tuple[np.ndarray, np.ndarray, int]:
    """Extract straight wall-to-wall mullions inside a cropped aperture and greedily accept peel-safe bars."""
    ch, cw = aperture_crop.shape
    mullion_out = np.zeros((ch, cw), dtype=bool)
    if not dark_crop.any():
        return aperture_crop.copy(), mullion_out, 0

    # Deduplicate candidate frame orientations: image axes + minAreaRect principal axes
    raw_angles = [0.0, 90.0, rect_angle_deg % 180.0, (rect_angle_deg + 90.0) % 180.0]
    angles: List[float] = []
    for ang in raw_angles:
        a = ang % 180.0
        if all(min(abs(a - ex), 180.0 - abs(a - ex)) > 5.0 for ex in angles):
            angles.append(a)

    # Boundary band (within 1.4 mm of exterior of aperture) for wall-to-wall endpoint verification
    edt_ap = cv2.distanceTransform(
        np.pad(aperture_crop.astype(np.uint8), 1, mode="constant", constant_values=0),
        cv2.DIST_L2,
        5,
    )[1:-1, 1:-1]
    boundary_band = aperture_crop & (edt_ap <= max(1.5, 1.4 * ppm))

    pad_rot = max(ch, cw) // 2 + 4
    ap_pad = np.pad(aperture_crop.astype(np.uint8), pad_rot, mode="constant", constant_values=0)
    dk_pad = np.pad(dark_crop.astype(np.uint8), pad_rot, mode="constant", constant_values=0)
    ph, pw = ap_pad.shape
    center = (pw * 0.5, ph * 0.5)

    # Collect straight wall-to-wall bar candidates: (contrast_energy, bar_mask)
    candidates: List[Tuple[float, np.ndarray]] = []
    min_w_px = max(2, int(math.ceil(min_mullion_mm * ppm)))

    for ang in angles:
        M_fwd = cv2.getRotationMatrix2D(center, ang, 1.0)
        M_inv = cv2.getRotationMatrix2D(center, -ang, 1.0)
        ap_r = cv2.warpAffine(ap_pad, M_fwd, (pw, ph), flags=cv2.INTER_NEAREST) > 0
        dk_r = cv2.warpAffine(dk_pad, M_fwd, (pw, ph), flags=cv2.INTER_NEAREST) > 0
        xs_ap = np.where(ap_r)[1]
        if xs_ap.size == 0:
            continue
        span_w_px = float(xs_ap.max() - xs_ap.min() + 1)
        L_span = max(3, int(round(max(3.0 * ppm, 0.50 * span_w_px))))
        # Use a gentle 3-px vertical tolerance to survive slight photographic skew across a sash bar
        k_line = np.ones((1, L_span), dtype=np.uint8)
        dk_closed = cv2.morphologyEx(dk_r.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
        opened = cv2.morphologyEx(dk_closed, cv2.MORPH_OPEN, k_line)
        if not opened.any():
            continue
        n_b, cc_b, st_b, _ = cv2.connectedComponentsWithStats(opened, connectivity=8)
        for bid in range(1, n_b):
            bm_r = cc_b == bid
            by_r, bx_r = np.where(bm_r)
            if by_r.size < L_span:
                continue
            y_mid = float(np.median(by_r))
            meas_thick_px = float(np.percentile(by_r, 90) - np.percentile(by_r, 10) + 1.0)
            bar_thick = max(min_w_px, int(round(meas_thick_px)))
            # Rotate bar back to crop coordinates to check opposing wall-to-wall reach
            bm_back = cv2.warpAffine(bm_r.astype(np.uint8), M_inv, (pw, ph), flags=cv2.INTER_NEAREST)[
                pad_rot : pad_rot + ch, pad_rot : pad_rot + cw
            ] > 0
            bm_back &= aperture_crop
            if not bm_back.any():
                continue
            # Project onto axis along ang to test both extreme endpoints
            rad = math.radians(ang)
            ux, uy = math.cos(rad), math.sin(rad)
            ys_b, xs_b = np.where(bm_back)
            proj = xs_b * ux + ys_b * uy
            p_min, p_max = float(proj.min()), float(proj.max())
            if (p_max - p_min) < max(2.5 * ppm, 0.45 * span_w_px):
                continue
            end_lo = bm_back & False
            end_hi = bm_back & False
            end_lo[ys_b[proj <= p_min + max(2.0, 1.2 * ppm)], xs_b[proj <= p_min + max(2.0, 1.2 * ppm)]] = True
            end_hi[ys_b[proj >= p_max - max(2.0, 1.2 * ppm)], xs_b[proj >= p_max - max(2.0, 1.2 * ppm)]] = True
            if not ((end_lo & boundary_band).any() and (end_hi & boundary_band).any()):
                continue

            # Render crisp straight wall-to-wall centerline bar at peel-safe width, clipped to aperture
            line_r = np.zeros((ph, pw), dtype=np.uint8)
            row_ap_xs = np.where(ap_r[int(round(y_mid)), :])[0]
            if row_ap_xs.size < 2:
                continue
            cv2.line(
                line_r,
                (int(row_ap_xs.min()) - 2, int(round(y_mid))),
                (int(row_ap_xs.max()) + 2, int(round(y_mid))),
                1,
                thickness=bar_thick,
            )
            bar_crop = (
                cv2.warpAffine(line_r, M_inv, (pw, ph), flags=cv2.INTER_NEAREST)[
                    pad_rot : pad_rot + ch, pad_rot : pad_rot + cw
                ]
                > 0
            ) & aperture_crop
            if not bar_crop.any():
                continue
            energy = float(np.maximum(0.0, L_pane - L_crop[bar_crop]).sum())
            candidates.append((energy, bar_crop))

    # Greedily accept highest-contrast mullions only if every resulting sub-pane stays cuttable
    candidates.sort(key=lambda item: item[0], reverse=True)
    accepted_mullions = np.zeros((ch, cw), dtype=bool)
    n_accepted = 0
    ppm2 = ppm * ppm

    for _energy, bar_mask in candidates:
        # Skip near-duplicate overlapping bars
        if accepted_mullions.any() and float((bar_mask & accepted_mullions).sum()) / max(float(bar_mask.sum()), 1.0) > 0.65:
            continue
        trial_mul = accepted_mullions | bar_mask
        trial_panes = aperture_crop & (~trial_mul)
        if not trial_panes.any():
            continue
        n_sp, cc_sp, st_sp, _ = cv2.connectedComponentsWithStats(trial_panes.astype(np.uint8), connectivity=8)
        if n_sp <= 1:
            continue
        subpanes_ok = True
        for sid in range(1, n_sp):
            a_mm2 = float(st_sp[sid, cv2.CC_STAT_AREA]) / ppm2
            if a_mm2 < min_subpane_area_mm2:
                subpanes_ok = False
                break
            sm = (cc_sp == sid).astype(np.uint8)
            edt_s = cv2.distanceTransform(np.pad(sm, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
            if (2.0 * float(edt_s.max()) / ppm) < min_subpane_diam_mm:
                subpanes_ok = False
                break
        if subpanes_ok:
            accepted_mullions = trial_mul
            n_accepted += 1

    pane_crop = aperture_crop & (~accepted_mullions)
    return pane_crop, accepted_mullions, n_accepted


def detect_class_a_apertures(
    source_rgb: np.ndarray,
    ppm: float,
    text_boxes: Optional[Iterable[Any]] = None,
    exclude_mask: Optional[np.ndarray] = None,
    min_area_mm2: float = 8.0,
    max_area_frac: float = 0.08,
    min_mullion_mm: float = 1.45,
) -> Dict[str, Any]:
    """Detect enclosed luminous Class-A architectural apertures, discarding interior clutter while retaining peel-safe mullions."""
    H, W = source_rgb.shape[:2]
    ppm_f = max(float(ppm), 1e-3)
    ppm2 = ppm_f * ppm_f
    canvas_area_mm2 = float(H * W) / ppm2

    lab = _rgb_to_lab(source_rgb)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]

    # 1. Multi-scale local luminous core extraction (captures both small panes and mid-size backlit windows)
    L_bg_s = cv2.GaussianBlur(L, (0, 0), sigmaX=max(1.0, 4.5 * ppm_f))
    L_bg_l = cv2.GaussianBlur(L, (0, 0), sigmaX=max(2.0, 9.0 * ppm_f))
    L_bg = np.minimum(L_bg_s, L_bg_l)
    seed_raw = ((L - L_bg) >= 16.0) & (L >= 42.0)

    # Remove 1-px noise glints (roof shingles/snow speckles) without eroding narrow sub-panes
    k_den = _disk_kernel(max(1.0, 0.22 * ppm_f))
    seed_den = cv2.morphologyEx(seed_raw.astype(np.uint8), cv2.MORPH_OPEN, k_den) > 0
    n_cc, cc_raw, st_raw, _ = cv2.connectedComponentsWithStats(seed_den.astype(np.uint8), connectivity=8)

    border_ids = set(
        np.unique(np.concatenate([cc_raw[0, :], cc_raw[-1, :], cc_raw[:, 0], cc_raw[:, -1]])).tolist()
    )
    # Estimate border-touching background/sky color for general foliage sky-gap discrimination
    border_sky_mask = np.zeros((H, W), dtype=bool)
    for bid in border_ids:
        if bid > 0:
            border_sky_mask |= (cc_raw == bid) & (L >= 50.0)
    border_sky_lab = np.median(lab[border_sky_mask], axis=0) if int(border_sky_mask.sum()) >= 16 else None

    min_pane_px = max(4, int(round(0.8 * ppm2)))
    pane_ids: List[int] = []
    pane_ab: Dict[int, np.ndarray] = {}
    pane_bbox: Dict[int, Tuple[int, int, int, int]] = {}
    clean_seed = np.zeros((H, W), dtype=bool)
    for cid in range(1, n_cc):
        if cid in border_ids:
            continue
        if int(st_raw[cid, cv2.CC_STAT_AREA]) < min_pane_px:
            continue
        pm = cc_raw == cid
        clean_seed |= pm
        pane_ids.append(cid)
        pane_ab[cid] = np.array([float(np.median(a[pm])), float(np.median(b[pm]))], dtype=np.float32)
        x0, y0, cw, ch = (
            int(st_raw[cid, cv2.CC_STAT_LEFT]),
            int(st_raw[cid, cv2.CC_STAT_TOP]),
            int(st_raw[cid, cv2.CC_STAT_WIDTH]),
            int(st_raw[cid, cv2.CC_STAT_HEIGHT]),
        )
        pane_bbox[cid] = (x0, y0, x0 + cw, y0 + ch)

    # 2. Color-coherent sash grouping (prevents neutral sunlit roof shingles merging into warm dormer windows)
    r_sash_px = max(2, int(round(2.35 * ppm_f)))
    gap_px = 2 * r_sash_px + 2
    parent = {cid: cid for cid in pane_ids}

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(x: int, y: int) -> None:
        rx, ry = _find(x), _find(y)
        if rx != ry:
            parent[rx] = ry

    for i_p, ci in enumerate(pane_ids):
        ax1, ay1, ax2, ay2 = pane_bbox[ci]
        ab_i = pane_ab[ci]
        for cj in pane_ids[i_p + 1 :]:
            bx1, by1, bx2, by2 = pane_bbox[cj]
            if bx1 > ax2 + gap_px or ax1 > bx2 + gap_px or by1 > ay2 + gap_px or ay1 > by2 + gap_px:
                continue
            ab_j = pane_ab[cj]
            ab_dist = float(np.linalg.norm(ab_i - ab_j))
            ci_ch = float(math.hypot(float(ab_i[0]), float(ab_i[1])))
            cj_ch = float(math.hypot(float(ab_j[0]), float(ab_j[1])))
            same_hue = (
                ci_ch >= 14.0
                and cj_ch >= 14.0
                and (float(ab_i[0] * ab_j[0] + ab_i[1] * ab_j[1]) / (ci_ch * cj_ch)) >= 0.82
            )
            if ab_dist > 36.0 and not same_hue:
                continue
            # Exact pixel proximity check within tight crop
            ux1, uy1 = max(0, min(ax1, bx1) - 1), max(0, min(ay1, by1) - 1)
            ux2, uy2 = min(W, max(ax2, bx2) + 1), min(H, max(ay2, by2) + 1)
            mi = (cc_raw[uy1:uy2, ux1:ux2] == ci).astype(np.uint8)
            mj = cc_raw[uy1:uy2, ux1:ux2] == cj
            dist_i = cv2.distanceTransform(1 - mi, cv2.DIST_L2, 5)
            if float(dist_i[mj].min()) <= float(gap_px):
                _union(ci, cj)

    groups: Dict[int, List[int]] = {}
    for cid in pane_ids:
        groups.setdefault(_find(cid), []).append(cid)

    # Build semantic exclusion mask (OCR text + caller exclude_mask)
    sem_excl = _rasterize_text_boxes((H, W), text_boxes, pad_px=max(2, int(round(2.0 * ppm_f))))
    if exclude_mask is not None and exclude_mask.shape == (H, W):
        sem_excl |= exclude_mask.astype(bool)

    k_sash = _disk_kernel(r_sash_px)
    k_ring = _disk_kernel(max(1.0, 1.5 * ppm_f))
    k_fillet = _disk_kernel(max(1.0, 0.5 * ppm_f))

    aperture_mask = np.zeros((H, W), dtype=bool)
    pane_mask = np.zeros((H, W), dtype=bool)
    mullion_mask = np.zeros((H, W), dtype=bool)
    clutter_mask = np.zeros((H, W), dtype=bool)
    apertures: List[Dict[str, Any]] = []

    for members in groups.values():
        gx1 = min(pane_bbox[c][0] for c in members)
        gy1 = min(pane_bbox[c][1] for c in members)
        gx2 = max(pane_bbox[c][2] for c in members)
        gy2 = max(pane_bbox[c][3] for c in members)
        pad = r_sash_px + max(4, int(round(2.5 * ppm_f)))
        rx1, ry1 = max(0, gx1 - pad), max(0, gy1 - pad)
        rx2, ry2 = min(W, gx2 + pad), min(H, gy2 + pad)

        sub_seed = np.isin(cc_raw[ry1:ry2, rx1:rx2], members)
        if len(members) >= 2:
            sub_cl = cv2.morphologyEx(sub_seed.astype(np.uint8), cv2.MORPH_CLOSE, k_sash) > 0
            sub_ap = ndimage.binary_fill_holes(sub_cl)
        else:
            # Single isolated luminous region: fill true interior cavities without bridging concave stars/clouds
            sub_ap = ndimage.binary_fill_holes(sub_seed)

        # Keep largest connected component BEFORE corner filleting so stars/clouds aren't artificially rounded
        n_g, cc_g, st_g, _ = cv2.connectedComponentsWithStats(sub_ap.astype(np.uint8), connectivity=8)
        if n_g <= 1:
            continue
        best_g = 1 + int(np.argmax(st_g[1:, cv2.CC_STAT_AREA]))
        sub_ap = cc_g == best_g

        area_mm2 = float(sub_ap.sum()) / ppm2
        # Gate 2: Scale Guard (rejects sub-cuttable specks AND huge open hero storefronts)
        if not (min_area_mm2 <= area_mm2 <= max_area_frac * canvas_area_mm2):
            continue

        # Gate 3: Semantic Guard (zero intersection with text boxes or caller exclude mask)
        if (sub_ap & sem_excl[ry1:ry2, rx1:rx2]).any():
            continue

        # Gate 1: Enclosure (dark structural frame ring around luminous pane)
        sub_ring = (cv2.dilate(sub_ap.astype(np.uint8), k_ring) > 0) & (~sub_ap)
        if not sub_ring.any():
            continue
        L_sub = L[ry1:ry2, rx1:rx2]
        dark_ring_frac = float((L_sub[sub_ring] < 42.0).mean())
        bright_in = sub_ap & sub_seed
        if not bright_in.any():
            bright_in = sub_ap
        L_pane = float(L_sub[bright_in].mean())
        dL_enc = L_pane - float(L_sub[sub_ring].mean())
        if dark_ring_frac < 0.75 or dL_enc < 22.0:
            continue

        # Gate 4: Architectural Shape Regularity (solidity >= 0.78 and polygon 3..6 or circularity >= 0.78)
        cnts, _ = cv2.findContours(sub_ap.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        cnt_area = float(cv2.contourArea(cnt))
        hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
        solidity = cnt_area / max(hull_area, 1.0)
        perim = float(cv2.arcLength(cnt, True))
        dp_verts = len(cv2.approxPolyDP(cnt, 0.04 * perim, True))
        circularity = (4.0 * math.pi * cnt_area) / max(perim * perim, 1.0)
        if solidity < 0.78 or not (3 <= dp_verts <= 6 or circularity >= 0.78):
            continue

        # Reject multi-object open scenes (high chromatic variance across luminous interior)
        ab_std = float(np.hypot(a[ry1:ry2, rx1:rx2][bright_in].std(), b[ry1:ry2, rx1:rx2][bright_in].std()))
        if ab_std > 22.0 and area_mm2 > 0.025 * canvas_area_mm2:
            continue

        # Reject dull mid-grey ambient haze peeking through foliage (require genuinely luminous or glowing pane)
        pane_lab_med = np.median(lab[ry1:ry2, rx1:rx2][bright_in], axis=0)
        pane_chroma = float(math.hypot(float(pane_lab_med[1]), float(pane_lab_med[2])))
        if L_pane < 66.0 and not (pane_chroma >= 16.0 and L_pane >= 50.0):
            continue

        # Reject tiny non-rectilinear foliage sky-peek gaps matching border sky color
        if border_sky_lab is not None and area_mm2 < 35.0:
            dE_sky = float(np.linalg.norm(pane_lab_med - border_sky_lab))
            if dE_sky < 14.0 and _contour_rectilinearity(sub_ap, ppm_f) < 0.45:
                continue

        # Gate 5: Internal clutter / mullion presence strictly inside interior (excludes 1-px AA rim on solid shapes)
        sub_inner = cv2.erode(sub_ap.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
        sub_dark = sub_ap & (L_sub < (L_pane - 16.0))
        clutter_frac = (
            float((sub_dark & sub_inner).sum()) / max(float(sub_inner.sum()), 1.0)
            if sub_inner.any()
            else 0.0
        )
        if not (0.05 <= clutter_frac <= 0.60):
            continue

        # Post-gate architectural polygon regularization + 0.5 mm corner filleting (crisp panes, 0 hairpins)
        sub_fil = cv2.morphologyEx(sub_ap.astype(np.uint8), cv2.MORPH_OPEN, k_fillet)
        sub_fil = cv2.morphologyEx(sub_fil, cv2.MORPH_CLOSE, k_fillet) > 0
        if sub_fil.any():
            sub_ap = ndimage.binary_fill_holes(sub_fil)
            cnts_f, _ = cv2.findContours(sub_ap.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_f:
                cf = max(cnts_f, key=cv2.contourArea)
                pf = float(cv2.arcLength(cf, True))
                poly_f = cv2.approxPolyDP(cf, 0.022 * pf, True)
                if 3 <= len(poly_f) <= 7:
                    poly_m = np.zeros_like(sub_ap, dtype=np.uint8)
                    cv2.fillPoly(poly_m, [poly_f], 1)
                    poly_m = cv2.morphologyEx(poly_m, cv2.MORPH_OPEN, k_fillet)
                    poly_m = cv2.morphologyEx(poly_m, cv2.MORPH_CLOSE, k_fillet)
                    # Keep polygon simplification only if it stays faithful to the window (IoU >= 0.80)
                    pm_b = poly_m > 0
                    iou_p = float((pm_b & sub_ap).sum()) / max(float((pm_b | sub_ap).sum()), 1.0)
                    if iou_p >= 0.80:
                        sub_ap = pm_b
            sub_dark = sub_ap & (L_sub < (L_pane - 16.0))
            area_mm2 = float(sub_ap.sum()) / ppm2

        # Step 3 & 4: Wall-to-wall mullion extraction & peel-safe hardening
        rect_angle = float(cv2.minAreaRect(cnt)[2])
        sub_panes, sub_mullions, n_mul = _extract_wall_to_wall_mullions(
            sub_ap,
            sub_dark,
            L_sub,
            L_pane,
            ppm_f,
            rect_angle,
            min_mullion_mm=min_mullion_mm,
        )
        # Reject ragged foliage-occluded sky/snow clusters (heavy dark branches, zero structural mullions, low rectilinearity)
        if len(members) >= 2 and clutter_frac >= 0.40 and n_mul == 0 and _contour_rectilinearity(sub_ap, ppm_f) < 0.45:
            continue
        sub_clutter = sub_dark & (~sub_mullions)

        # Median luminous pane RGB and enclosing dark frame RGB
        rgb_sub = source_rgb[ry1:ry2, rx1:rx2]
        pane_rgb = np.median(rgb_sub[bright_in], axis=0).round().astype(np.uint8)
        ring_dark_px = sub_ring & (L_sub < 42.0)
        frame_rgb = (
            np.median(rgb_sub[ring_dark_px], axis=0).round().astype(np.uint8)
            if ring_dark_px.any()
            else np.median(rgb_sub[sub_ring], axis=0).round().astype(np.uint8)
        )

        # Assemble full-res masks for this aperture
        full_ap = np.zeros((H, W), dtype=bool)
        full_pn = np.zeros((H, W), dtype=bool)
        full_ml = np.zeros((H, W), dtype=bool)
        full_cl = np.zeros((H, W), dtype=bool)
        full_ap[ry1:ry2, rx1:rx2] = sub_ap
        full_pn[ry1:ry2, rx1:rx2] = sub_panes
        full_ml[ry1:ry2, rx1:rx2] = sub_mullions
        full_cl[ry1:ry2, rx1:rx2] = sub_clutter

        aperture_mask |= full_ap
        pane_mask |= full_pn
        mullion_mask |= full_ml
        clutter_mask |= full_cl

        ys_f, xs_f = np.where(full_ap)
        apertures.append({
            "mask": full_ap,
            "pane_mask": full_pn,
            "mullion_mask": full_ml,
            "clutter_mask": full_cl,
            "pane_lab": pane_lab_med.astype(np.float32),
            "pane_rgb": tuple(int(v) for v in pane_rgb),
            "frame_rgb": tuple(int(v) for v in frame_rgb),
            "area_mm2": round(area_mm2, 2),
            "bbox_px": (int(xs_f.min()), int(ys_f.min()), int(xs_f.max()) + 1, int(ys_f.max()) + 1),
            "solidity": round(solidity, 3),
            "dark_ring_frac": round(dark_ring_frac, 3),
            "clutter_frac": round(clutter_frac, 3),
            "n_mullions": int(n_mul),
        })

    return {
        "aperture_mask": aperture_mask,
        "pane_mask": pane_mask,
        "mullion_mask": mullion_mask,
        "clutter_mask": clutter_mask,
        "apertures": apertures,
        "count": len(apertures),
    }


def simplify_aperture_interiors(
    source_rgb: np.ndarray,
    ppm: float,
    aperture_result: Optional[Dict[str, Any]] = None,
    text_boxes: Optional[Iterable[Any]] = None,
    exclude_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Collapse interior clutter inside Class-A apertures into uniform luminous panes separated by crisp mullions."""
    res = (
        aperture_result
        if aperture_result is not None
        else detect_class_a_apertures(source_rgb, ppm, text_boxes=text_boxes, exclude_mask=exclude_mask)
    )
    out = np.asarray(source_rgb, dtype=np.uint8).copy()
    for ap in res.get("apertures", ()):
        pm = ap["pane_mask"]
        mm = ap["mullion_mask"]
        if pm.any():
            out[pm] = np.array(ap["pane_rgb"], dtype=np.uint8)
        if mm.any():
            out[mm] = np.array(ap["frame_rgb"], dtype=np.uint8)
    return out, res


def detect_class_b_water_basin(
    source_rgb: np.ndarray,
    ppm: float,
    foreground_exclude_mask: Optional[np.ndarray] = None,
    min_contiguous_strips: int = 3,
    min_strip_sym: float = 0.42,
    min_strip_ah: float = 1.18,
    min_ah_ratio: float = 1.15,
    max_fresnel_l_excess: float = 8.0,
) -> Dict[str, Any]:
    """Detect vertically mirrored Class-B reflective water basins, smooth shoreline y_h(x), and reflection masks."""
    H0, W0 = source_rgb.shape[:2]
    empty_b = np.zeros((H0, W0), dtype=bool)
    empty_f = np.zeros((H0, W0), dtype=np.float32)

    if H0 < 32 or W0 < 32:
        return {
            "is_water": False,
            "confidence": 0.0,
            "water_mask": empty_b,
            "shoreline_y": None,
            "reflection_strength_map": empty_f,
            "warm_reflection_mask": empty_b.copy(),
            "cool_reflection_mask": empty_b.copy(),
            "diagnostics": {"reason": "image_too_small"},
        }

    # 1. Compute unblurred ripple-preserving Sobel gradient energies at mid-resolution (<=512 px)
    Wt = min(W0, 512)
    Ht = max(64, int(round(H0 * Wt / float(W0))))
    mid_rgb = cv2.resize(source_rgb, (Wt, Ht), interpolation=cv2.INTER_AREA)
    L_mid = _rgb_to_lab(mid_rgb)[..., 0]
    gx_m = cv2.Sobel(L_mid, cv2.CV_32F, 1, 0, ksize=3)
    gy_m = cv2.Sobel(L_mid, cv2.CV_32F, 0, 1, ksize=3)
    sig_g = max(2.5, 0.006 * min(Ht, Wt))
    agx_mid = cv2.GaussianBlur(np.abs(gx_m), (0, 0), sigmaX=sig_g)
    agy_mid = cv2.GaussianBlur(np.abs(gy_m), (0, 0), sigmaX=sig_g)
    ah_mid = agy_mid / (agx_mid + 0.6)

    # 2. Downsample to Ws = 240 for smooth multi-strip Fresnel-weighted mirror symmetry + Viterbi shoreline
    Ws = min(240, W0)
    Hs = max(64, int(round(H0 * Ws / float(W0))))
    small_rgb = cv2.resize(source_rgb, (Ws, Hs), interpolation=cv2.INTER_AREA)
    lab_s = cv2.GaussianBlur(_rgb_to_lab(small_rgb), (0, 0), sigmaX=1.2)
    Ls, as_, bs_ = lab_s[..., 0], lab_s[..., 1], lab_s[..., 2]

    agx_s = cv2.resize(agx_mid, (Ws, Hs), interpolation=cv2.INTER_AREA)
    agy_s = cv2.resize(agy_mid, (Ws, Hs), interpolation=cv2.INTER_AREA)
    e_h_raw = np.abs(cv2.Sobel(Ls, cv2.CV_32F, 0, 1, ksize=3))
    e_h_norm = np.clip(e_h_raw / (float(np.percentile(e_h_raw, 95)) + 1e-6), 0.0, 1.0)

    M = 8
    strip_w = max(8, int(round(0.25 * Ws)))
    starts = np.linspace(0, max(0, Ws - strip_w), M).round().astype(int)
    y_lo = int(round(0.35 * Hs))
    y_hi = int(round(0.85 * Hs))
    ys = np.arange(y_lo, y_hi + 1, 2, dtype=np.int32)
    if ys.size == 0:
        ys = np.array([Hs // 2], dtype=np.int32)

    S_sym = np.zeros((M, len(ys)), dtype=np.float32)
    AH_below = np.zeros((M, len(ys)), dtype=np.float32)
    AH_above = np.zeros((M, len(ys)), dtype=np.float32)
    EH = np.zeros((M, len(ys)), dtype=np.float32)

    d_min = max(2, int(round(0.03 * Hs)))
    d_cap = int(round(0.35 * Hs))
    decay_h = max(4.0, 0.18 * Hs)

    for m_i, x0 in enumerate(starts):
        x1 = min(Ws, x0 + strip_w)
        sw = max(1, x1 - x0)
        Lm, am, bm = Ls[:, x0:x1], as_[:, x0:x1], bs_[:, x0:x1]
        agx_m_s, agy_m_s = agx_s[:, x0:x1], agy_s[:, x0:x1]
        ehm = e_h_norm[:, x0:x1]

        for yi, y in enumerate(ys):
            d_max = min(int(y), Hs - 1 - int(y), d_cap)
            if d_max <= d_min + 2:
                continue
            ds = np.arange(d_min, d_max, dtype=np.float32)
            w_d = np.exp(-ds / decay_h)
            ww = w_d[:, None]
            w_sum = float(w_d.sum()) * sw

            b_L = Lm[y + d_min : y + d_max]
            b_a = am[y + d_min : y + d_max]
            b_b = bm[y + d_min : y + d_max]
            sig_col = math.sqrt(float(b_L.var() + b_a.var() + b_b.var()))
            g_act = float(np.clip((sig_col - 4.0) / 8.0, 0.0, 1.0))
            if g_act <= 1e-4:
                continue

            best_s = 0.0
            y_dn = (y + ds).astype(np.int32)
            for gamma in (0.85, 1.0, 1.15):
                y_up = np.clip(np.rint(y - ds / gamma).astype(np.int32), 0, Hs - 1)
                ncc_tot = 0.0
                for ch, wt in ((Lm, 0.50), (am, 0.25), (bm, 0.25)):
                    u = ch[y_up]
                    v = ch[y_dn]
                    du = u - float((u * ww).sum()) / w_sum
                    dv = v - float((v * ww).sum()) / w_sum
                    num = float((ww * du * dv).sum())
                    den = math.sqrt(float((ww * du * du).sum()) * float((ww * dv * dv).sum())) + 1e-6
                    ncc_tot += wt * (num / den)
                if ncc_tot > best_s:
                    best_s = ncc_tot

            S_sym[m_i, yi] = g_act * best_s
            AH_below[m_i, yi] = float(agy_m_s[y + d_min : y + d_max].mean()) / (
                float(agx_m_s[y + d_min : y + d_max].mean()) + 0.6
            )
            y_a0 = max(0, int(y) - d_max)
            AH_above[m_i, yi] = float(agy_m_s[y_a0:y].mean()) / (float(agx_m_s[y_a0:y].mean()) + 0.6)
            EH[m_i, yi] = float(ehm[max(0, y - 2) : min(Hs, y + 3)].mean())

    # 1D Viterbi DP for smooth shoreline across strips
    unary = S_sym * np.clip((AH_below - 1.0) / 0.6, 0.0, 1.0) * (0.6 + 0.4 * EH)
    dp = np.zeros_like(unary)
    ptr = np.zeros(unary.shape, dtype=np.int32)
    dp[0] = unary[0]
    for m_i in range(1, M):
        for yi in range(len(ys)):
            pen = 0.15 * np.abs(ys - ys[yi]) / float(Hs)
            vals = dp[m_i - 1] - pen
            bi = int(np.argmax(vals))
            dp[m_i, yi] = unary[m_i, yi] + vals[bi]
            ptr[m_i, yi] = bi

    path = np.zeros(M, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for m_i in range(M - 2, -1, -1):
        path[m_i] = ptr[m_i + 1, path[m_i + 1]]

    strip_syms = np.array([float(S_sym[m_i, path[m_i]]) for m_i in range(M)], dtype=np.float32)
    strip_ah_b = np.array([float(AH_below[m_i, path[m_i]]) for m_i in range(M)], dtype=np.float32)
    strip_ah_a = np.array([float(AH_above[m_i, path[m_i]]) for m_i in range(M)], dtype=np.float32)
    strip_eh = np.array([float(EH[m_i, path[m_i]]) for m_i in range(M)], dtype=np.float32)
    strip_y = np.array([float(ys[path[m_i]]) for m_i in range(M)], dtype=np.float32)

    valid_strips = (strip_syms >= min_strip_sym) & (strip_ah_b >= min_strip_ah)
    max_contig = cur = 0
    for ok in valid_strips:
        cur = cur + 1 if ok else 0
        max_contig = max(max_contig, cur)

    # Interpolate smooth shoreline y_h(x) to full resolution
    strip_xc = (starts + 0.5 * strip_w) * (W0 / float(Ws))
    strip_yc_full = strip_y * (H0 / float(Hs))
    x_full = np.arange(W0, dtype=np.float32)
    if len(np.unique(strip_xc)) >= 4:
        cs = CubicSpline(strip_xc, strip_yc_full, bc_type="natural")
        shoreline_y = np.clip(cs(x_full), 0.30 * H0, 0.90 * H0).astype(np.float32)
    else:
        shoreline_y = np.interp(x_full, strip_xc, strip_yc_full).astype(np.float32)

    # 3. Evaluate all 4 False-Positive-Free Water Basin Activation Gates
    ah_b_mean = float(strip_ah_b[valid_strips].mean()) if valid_strips.any() else float(strip_ah_b.mean())
    ah_a_mean = float(strip_ah_a[valid_strips].mean()) if valid_strips.any() else float(strip_ah_a.mean())
    ah_ratio = ah_b_mean / max(ah_a_mean, 0.35)

    # Localized shoreline horizontal edge peak (periodic horizontal stripes have low prominence ratio!)
    eh_peak = float(np.percentile(strip_eh, 75))
    eh_bg_below = []
    l_below_vals, l_above_vals = [], []
    for m_i, x0 in enumerate(starts):
        x1 = min(Ws, x0 + strip_w)
        yy = int(round(strip_y[m_i]))
        eh_bg_below.append(float(e_h_norm[min(Hs - 1, yy + 4) :, x0:x1].mean()))
        l_below_vals.append(float(Ls[yy:, x0:x1].mean()))
        l_above_vals.append(float(Ls[: max(1, yy), x0:x1].mean()))
    eh_prominence = eh_peak / max(float(np.mean(eh_bg_below)), 0.05)
    l_below_mean = float(np.mean(l_below_vals))
    l_above_mean = float(np.mean(l_above_vals))

    gate_strips = max_contig >= min_contiguous_strips
    gate_asym = (ah_ratio >= min_ah_ratio) or (eh_peak >= 0.55 and eh_prominence >= 1.35)
    gate_fresnel = l_below_mean <= (l_above_mean + max_fresnel_l_excess)
    is_water = bool(gate_strips and gate_asym and gate_fresnel)

    diagnostics = {
        "max_contiguous_strips": int(max_contig),
        "mean_sym": round(float(strip_syms.mean()), 3),
        "ah_below": round(ah_b_mean, 3),
        "ah_above": round(ah_a_mean, 3),
        "ah_ratio": round(ah_ratio, 3),
        "eh_peak": round(eh_peak, 3),
        "eh_prominence": round(eh_prominence, 3),
        "l_below": round(l_below_mean, 2),
        "l_above": round(l_above_mean, 2),
        "gates": {"strips": gate_strips, "asymmetry": gate_asym, "fresnel": gate_fresnel},
    }

    if not is_water:
        return {
            "is_water": False,
            "confidence": 0.0,
            "water_mask": empty_b,
            "shoreline_y": None,
            "reflection_strength_map": empty_f,
            "warm_reflection_mask": empty_b.copy(),
            "cool_reflection_mask": empty_b.copy(),
            "diagnostics": diagnostics,
        }

    # 4. Foreground Occluder Exclusion (excludes pier, canoe, cabin, rocks, and caller mask!)
    yy_grid = np.arange(H0, dtype=np.float32)[:, None]
    raw_water = yy_grid > shoreline_y[None, :]

    ah_full = cv2.resize(ah_mid, (W0, H0), interpolation=cv2.INTER_LINEAR)
    agx_full = cv2.resize(agx_mid, (W0, H0), interpolation=cv2.INTER_LINEAR)
    agy_full = cv2.resize(agy_mid, (W0, H0), interpolation=cv2.INTER_LINEAR)
    lab_full = _rgb_to_lab(source_rgb)
    L_full, a_full, b_full = lab_full[..., 0], lab_full[..., 1], lab_full[..., 2]

    # Deep open-water baseline (lower half of basin) for shoreline occluder discrimination
    deep_zone = yy_grid > (shoreline_y[None, :] + 0.12 * H0)
    deep_ref = deep_zone if int(deep_zone.sum()) >= 64 else raw_water
    L_water_med = float(np.median(L_full[deep_ref]))
    water_med_lab = np.median(lab_full[deep_ref], axis=0)

    # Mirrored source LAB across shoreline_y(x)
    y_mir = np.clip(np.rint(2.0 * shoreline_y[None, :] - yy_grid).astype(np.int32), 0, H0 - 1)
    xx_idx = np.broadcast_to(np.arange(W0, dtype=np.int32)[None, :], (H0, W0))
    mir_lab = lab_full[y_mir, xx_idx]
    mir_dE = np.linalg.norm(lab_full - mir_lab, axis=2)

    # Shoreline transition band: detect solid opaque occluders (docks, canoes, rocks, vertical posts)
    shore_band = raw_water & (yy_grid <= shoreline_y[None, :] + 0.14 * H0)
    grad_mag = np.hypot(agx_full, agy_full)
    grad_p75 = float(np.percentile(grad_mag[raw_water], 75)) if raw_water.any() else 1.0

    # Opaque foreground objects protruding across shoreline:
    # (a) non-water isotropic/vertical structures (rocks, boulders, vertical pilings, cabin wall), OR
    # (b) bright opaque shoreline decks/hulls with sharp edges that do NOT match their mirrored counterpart above
    iso_occ = shore_band & (ah_full < 0.92) & (grad_mag >= 0.65 * grad_p75)
    bright_plank_occ = (
        shore_band
        & (L_full > L_water_med + 14.0)
        & (mir_dE > 22.0)
        & ((grad_mag >= 0.80 * grad_p75) | (L_full > L_water_med + 22.0))
    )
    # Also peel solid dark-or-warm curved hulls sitting directly underneath shoreline planks (e.g. moored boats)
    k_occ_close = _disk_kernel(max(2.0, 1.8 * float(ppm)))
    occ_seed = cv2.morphologyEx((iso_occ | bright_plank_occ).astype(np.uint8), cv2.MORPH_CLOSE, k_occ_close) > 0
    # Include enclosed pockets between shoreline and occluder (e.g., boat tucked against dock/bank)
    shore_plus_occ = (~raw_water) | occ_seed
    shore_plus_occ = ndimage.binary_fill_holes(shore_plus_occ)
    # Keep only occluder pixels connected to the shoreline above (never carving isolated mid-lake reflections!)
    n_oc, cc_oc = cv2.connectedComponents((shore_plus_occ & raw_water).astype(np.uint8), connectivity=8)
    shore_touch_band = raw_water & (yy_grid <= shoreline_y[None, :] + max(3.0, 1.2 * float(ppm)))
    touch_ids = set(np.unique(cc_oc[shore_touch_band]).tolist()) - {0}
    auto_occluders = np.isin(cc_oc, list(touch_ids)) if touch_ids else np.zeros((H0, W0), dtype=bool)
    if auto_occluders.any():
        auto_occluders = cv2.dilate(auto_occluders.astype(np.uint8), _disk_kernel(max(1.0, 0.8 * float(ppm)))) > 0

    water_mask = raw_water & (~auto_occluders)
    if foreground_exclude_mask is not None and foreground_exclude_mask.shape == (H0, W0):
        water_mask &= ~foreground_exclude_mask.astype(bool)

    # Keep the single main connected water body
    n_w, cc_w, st_w, _ = cv2.connectedComponentsWithStats(water_mask.astype(np.uint8), connectivity=8)
    if n_w > 2:
        best_w = 1 + int(np.argmax(st_w[1:, cv2.CC_STAT_AREA]))
        water_mask = cc_w == best_w
    elif n_w <= 1:
        water_mask = empty_b.copy()

    if not water_mask.any():
        return {
            "is_water": False,
            "confidence": 0.0,
            "water_mask": empty_b,
            "shoreline_y": None,
            "reflection_strength_map": empty_f,
            "warm_reflection_mask": empty_b.copy(),
            "cool_reflection_mask": empty_b.copy(),
            "diagnostics": {**diagnostics, "reason": "empty_after_occluders"},
        }

    # 5. Extract continuous reflection strength & warm/cool reflection masks inside water_mask
    dE_from_water = np.linalg.norm(lab_full - water_med_lab[None, None, :], axis=2)
    mir_agree = np.clip(1.0 - mir_dE / 48.0, 0.0, 1.0)
    aniso_boost = np.clip((ah_full - 0.85) / 0.85, 0.25, 1.0)
    refl_raw = np.clip((dE_from_water - 5.0) / 26.0, 0.0, 1.0) * (0.45 + 0.55 * mir_agree) * aniso_boost
    reflection_strength_map = np.where(water_mask, refl_raw, 0.0).astype(np.float32)

    warm_reflection_mask = (
        water_mask
        & (reflection_strength_map >= 0.16)
        & (b_full > max(6.0, float(water_med_lab[2]) + 6.5))
        & (a_full > float(water_med_lab[1]) + 2.0)
        & (L_full >= L_water_med + 3.0)
    )
    cool_reflection_mask = (
        water_mask
        & (reflection_strength_map >= 0.20)
        & (~warm_reflection_mask)
        & (L_full >= L_water_med + 7.0)
    )

    conf = float(
        np.clip(
            0.45 * float(strip_syms[valid_strips].mean())
            + 0.30 * min(1.0, max_contig / 6.0)
            + 0.25 * np.clip((ah_ratio - 1.0) / 0.5, 0.0, 1.0),
            0.0,
            1.0,
        )
    )

    return {
        "is_water": True,
        "confidence": round(conf, 3),
        "water_mask": water_mask,
        "shoreline_y": shoreline_y,
        "reflection_strength_map": reflection_strength_map,
        "warm_reflection_mask": warm_reflection_mask,
        "cool_reflection_mask": cool_reflection_mask,
        "diagnostics": diagnostics,
    }
