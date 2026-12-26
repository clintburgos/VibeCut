"""Evaluate layer components for volumetric form eligibility and apply peel-safe stepped-contour relief bands while vetoing flat delicate features."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from contracts import RAMP_INTRA_MIN_DE, normalize_hex_color
from .semantic_detail_triage import (
    _color_to_lab,
    _detect_bilateral_eye_face_mask,
    _disk_kernel,
    _is_peel_safe_single_cc,
    _padded_edt,
    _rasterize_pen_paths,
    _rgb_to_lab,
)


def _compute_local_saliency(lab: np.ndarray, ppm: float) -> np.ndarray:
    """Deterministic multi-channel LAB contrast saliency in [0, 1] with zero external dependencies."""
    H, W = lab.shape[:2]
    sig = max(2.0, 0.025 * min(H, W))
    mean_lab = cv2.GaussianBlur(lab, (0, 0), sigmaX=sig)
    diff = np.linalg.norm(lab - mean_lab, axis=2)
    p95 = float(np.percentile(diff, 95)) + 1e-6
    sal = np.clip(diff / p95, 0.0, 1.0)
    return cv2.GaussianBlur(sal, (0, 0), sigmaX=max(1.0, 1.0 * ppm)).astype(np.float32)


def _detect_auto_text_rows(lab: np.ndarray, ppm: float) -> np.ndarray:
    """Detect horizontal high-contrast typography rows (>=4 aligned glyph blobs) when OCR boxes are absent."""
    H, W = lab.shape[:2]
    L = lab[..., 0]
    ppm_f = max(float(ppm), 1e-3)
    out = np.zeros((H, W), dtype=bool)

    # Check both dark-on-light and light-on-dark high-contrast compact glyph strokes
    L_bg = cv2.GaussianBlur(L, (0, 0), sigmaX=max(2.0, 6.0 * ppm_f))
    for diff in (L_bg - L, L - L_bg):
        bw = (diff >= 28.0).astype(np.uint8)
        n_cc, cc, st, cent = cv2.connectedComponentsWithStats(bw, connectivity=8)
        glyphs: List[Tuple[int, int, int, int, float]] = []
        for cid in range(1, n_cc):
            x0, y0, cw, ch, area = [int(v) for v in st[cid]]
            h_mm = ch / ppm_f
            w_mm = cw / ppm_f
            if not (2.5 <= h_mm <= 22.0 and 0.8 <= w_mm <= 22.0):
                continue
            if w_mm > 2.2 * h_mm:
                continue
            sub = (cc[y0 : y0 + ch, x0 : x0 + cw] == cid).astype(np.uint8)
            stroke_w_mm = 2.0 * float(_padded_edt(sub > 0).max()) / ppm_f
            if stroke_w_mm > 5.5:
                continue
            glyphs.append((x0, y0, x0 + cw, y0 + ch, float(cent[cid, 1])))

        if len(glyphs) < 4:
            continue
        glyphs.sort(key=lambda g: g[4])
        # Group glyphs sharing a consistent horizontal baseline & height
        used = [False] * len(glyphs)
        for i, gi in enumerate(glyphs):
            if used[i]:
                continue
            hi = gi[3] - gi[1]
            row = [gi]
            used[i] = True
            for j in range(i + 1, len(glyphs)):
                if used[j]:
                    continue
                gj = glyphs[j]
                hj = gj[3] - gj[1]
                if abs(gj[4] - gi[4]) <= 0.35 * max(hi, hj) and 0.65 <= (hj / max(float(hi), 1.0)) <= 1.55:
                    row.append(gj)
                    used[j] = True
            if len(row) >= 4:
                row.sort(key=lambda g: g[0])
                # Verify compact horizontal spacing (contiguous words, not scattered dots)
                gaps = [row[k + 1][0] - row[k][2] for k in range(len(row) - 1)]
                med_h = float(np.median([g[3] - g[1] for g in row]))
                close_links = sum(1 for gp in gaps if gp <= 2.2 * med_h)
                if close_links >= 3:
                    rx1 = max(0, min(g[0] for g in row))
                    ry1 = max(0, min(g[1] for g in row))
                    rx2 = min(W, max(g[2] for g in row))
                    ry2 = min(H, max(g[3] for g in row))
                    out[ry1:ry2, rx1:rx2] = True
    return out


def compute_depth_veto_mask(
    source_rgb: np.ndarray,
    ppm: float,
    text_boxes: Optional[Iterable[Any]] = None,
    pen_draw_paths: Optional[Iterable[Any]] = None,
    aperture_mask: Optional[np.ndarray] = None,
    preserve_eyes: Optional[np.ndarray] = None,
    eye_pair_hull: Optional[np.ndarray] = None,
    extra_veto_mask: Optional[np.ndarray] = None,
    auto_detect_faces: bool = True,
    auto_detect_text: bool = True,
) -> Dict[str, Any]:
    """Build combined V1 (text/pen), V2 (faces/eyes), and V3 (Class-A aperture) hard-veto masks."""
    H, W = source_rgb.shape[:2]
    ppm_f = max(float(ppm), 1e-3)
    lab = _rgb_to_lab(source_rgb)
    sal = _compute_local_saliency(lab, ppm_f)

    # V1: Text & Pen zones (dilated 4.0 mm)
    v1_raw = np.zeros((H, W), dtype=bool)
    if text_boxes:
        for tb in text_boxes:
            box = tb.get("bbox_px") if isinstance(tb, dict) else tb
            if box and len(box) >= 4:
                x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
                v1_raw[max(0, y1) : min(H, y2), max(0, x1) : min(W, x2)] = True
    if pen_draw_paths:
        v1_raw |= _rasterize_pen_paths((H, W), pen_draw_paths, ppm_f)
    if auto_detect_text:
        v1_raw |= _detect_auto_text_rows(lab, ppm_f)
    v1_mask = (
        cv2.dilate(v1_raw.astype(np.uint8), _disk_kernel(4.0 * ppm_f)) > 0
        if v1_raw.any()
        else np.zeros((H, W), dtype=bool)
    )

    # V2: Faces, eyes & small high-contrast facial marks (dilated 6.0 mm)
    v2_raw = np.zeros((H, W), dtype=bool)
    if preserve_eyes is not None and preserve_eyes.shape == (H, W):
        v2_raw |= np.asarray(preserve_eyes, dtype=bool)
    if eye_pair_hull is not None and eye_pair_hull.shape == (H, W):
        v2_raw |= np.asarray(eye_pair_hull, dtype=bool)
    if auto_detect_faces:
        face_hull_auto, _ = _detect_bilateral_eye_face_mask(lab, ppm_f, cy_shift=0.25, rx_scale=1.30, ry_scale=1.45)
        v2_raw |= face_hull_auto
    v2_mask = (
        cv2.dilate(v2_raw.astype(np.uint8), _disk_kernel(6.0 * ppm_f)) > 0
        if v2_raw.any()
        else np.zeros((H, W), dtype=bool)
    )

    # V3: Class-A architectural apertures (dilated 3.5 mm)
    v3_mask = np.zeros((H, W), dtype=bool)
    if aperture_mask is not None and aperture_mask.shape == (H, W) and np.any(aperture_mask):
        v3_mask = cv2.dilate(np.asarray(aperture_mask, dtype=np.uint8), _disk_kernel(3.5 * ppm_f)) > 0

    veto_mask = v1_mask | v2_mask | v3_mask
    if extra_veto_mask is not None and extra_veto_mask.shape == (H, W):
        veto_mask |= np.asarray(extra_veto_mask, dtype=bool)

    return {
        "veto_mask": veto_mask,
        "v1_text_pen": v1_mask,
        "v2_faces_eyes": v2_mask,
        "v3_apertures": v3_mask,
        "saliency_map": sal,
        "lab": lab,
    }


def _interior_contour_geometry(
    comp_mask: np.ndarray,
    ppm: float,
    border_margin_mm: float = 2.5,
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Return (r_ortho, interior_perim_mm, circularity, interior_pts, interior_normals) across outer & inner framed arcs."""
    H, W = comp_mask.shape
    cnts, _ = cv2.findContours(comp_mask.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 1.0, 0.0, 0.0, np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    bm_px = border_margin_mm * ppm
    step = max(2, int(round(1.2 * ppm)))

    # Select contour with the longest interior (non-canvas-border) silhouette arc (handles framed layers cleanly!)
    best_cnt = None
    best_int_len = -1.0
    for c in cnts:
        if len(c) < 12:
            continue
        p = c[:, 0, :].astype(np.float32)
        in_m = (p[:, 0] > bm_px) & (p[:, 0] < (W - 1.0 - bm_px)) & (p[:, 1] > bm_px) & (p[:, 1] < (H - 1.0 - bm_px))
        in_cnt = float(in_m.sum())
        if in_cnt > best_int_len:
            best_int_len = in_cnt
            best_cnt = c

    if best_cnt is None:
        best_cnt = max(cnts, key=cv2.contourArea)

    area = float(comp_mask.sum())
    perim_px = float(cv2.arcLength(best_cnt, True))
    circ = (4.0 * math.pi * area) / max(perim_px * perim_px, 1.0)

    pts = best_cnt[:, 0, :].astype(np.float32)
    n_pts = len(pts)
    if n_pts < 12:
        return 1.0, perim_px / ppm, circ, np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    interior = (
        (pts[:, 0] > bm_px)
        & (pts[:, 0] < (W - 1.0 - bm_px))
        & (pts[:, 1] > bm_px)
        & (pts[:, 1] < (H - 1.0 - bm_px))
    )
    p_prev = np.roll(pts, step, axis=0)
    p_next = np.roll(pts, -step, axis=0)
    dv = p_next - p_prev
    mag = np.hypot(dv[:, 0], dv[:, 1])

    # If comp_mask wraps all 4 canvas edges (framed shadowbox sheet), exclude straight inner mat-frame walls near edges
    wraps_frame = bool(
        comp_mask[0, :].any()
        and comp_mask[-1, :].any()
        and comp_mask[:, 0].any()
        and comp_mask[:, -1].any()
    )
    if wraps_frame:
        rim_px = min(14.0 * ppm, 0.12 * min(H, W))
        ang_raw = np.degrees(np.arctan2(np.abs(dv[:, 1]), np.abs(dv[:, 0]) + 1e-6))  # 0=horiz, 90=vert
        near_lr = (pts[:, 0] <= rim_px) | (pts[:, 0] >= (W - 1.0 - rim_px))
        near_tb = (pts[:, 1] <= rim_px) | (pts[:, 1] >= (H - 1.0 - rim_px))
        is_frame_wall = (near_lr & (ang_raw >= 82.0)) | (near_tb & (ang_raw <= 8.0))
        interior = interior & (~is_frame_wall)

    use_mask = interior if int(interior.sum()) >= 10 else np.ones(n_pts, dtype=bool)

    valid = use_mask & (mag > 1e-4)
    if not valid.any():
        return 1.0, perim_px / ppm, circ, np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32)

    rect_pts = pts[valid].reshape(-1, 1, 2)
    rect_ang = float(cv2.minAreaRect(rect_pts)[2]) % 90.0
    ang = np.degrees(np.arctan2(dv[valid, 1], dv[valid, 0])) % 90.0
    diff = np.abs(ang - rect_ang)
    diff = np.minimum(diff, 90.0 - diff)
    r_ortho = float((diff <= 8.0).mean())

    # Estimate interior silhouette arc length in mm
    seg_lens = np.hypot(*(np.roll(pts, -1, axis=0) - pts).T)
    int_perim_mm = float(seg_lens[use_mask].sum()) / ppm

    # Unit outward/inward normals at subsampled interior points (~every 1.5 mm)
    v_idx = np.where(valid)[0]
    stride = max(1, int(round(1.5 * ppm)))
    sel = v_idx[::stride]
    tx = dv[sel, 0] / mag[sel]
    ty = dv[sel, 1] / mag[sel]
    normals = np.column_stack([-ty, tx]).astype(np.float32)
    return r_ortho, int_perim_mm, circ, pts[sel], normals


def _measure_boundary_ramp_width_mm(
    lab: np.ndarray,
    pts: np.ndarray,
    normals: np.ndarray,
    ppm: float,
    half_span_mm: float = 5.0,
) -> float:
    """Measure median spatial width (mm) of 20%->80% source CIELAB transition across boundary normals."""
    if len(pts) == 0:
        return 0.0
    H, W = lab.shape[:2]
    n_samples = 21
    s_mm = np.linspace(-half_span_mm, half_span_mm, n_samples, dtype=np.float32)
    s_px = s_mm * float(ppm)

    # Cap normal probes to 120 evenly spaced points for deterministic sub-ms speed
    if len(pts) > 120:
        idx = np.linspace(0, len(pts) - 1, 120).round().astype(int)
        pts = pts[idx]
        normals = normals[idx]

    xs = np.clip(np.rint(pts[:, 0:1] + normals[:, 0:1] * s_px[None, :]).astype(np.int32), 0, W - 1)
    ys = np.clip(np.rint(pts[:, 1:2] + normals[:, 1:2] * s_px[None, :]).astype(np.int32), 0, H - 1)
    prof = lab[ys, xs]  # (K, n_samples, 3)

    c_lo = prof[:, :3, :].mean(axis=1)
    c_hi = prof[:, -3:, :].mean(axis=1)
    delta = c_hi - c_lo
    step_de = np.linalg.norm(delta, axis=1)
    good = step_de >= 8.0
    if not good.any():
        return 0.0

    u = delta[good] / step_de[good, None]
    proj = np.sum((prof[good] - c_lo[good, None, :]) * u[:, None, :], axis=2) / step_de[good, None]

    widths: List[float] = []
    for curve in proj:
        # Locate monotonic transition band around midpoint crossing
        c20 = np.where(curve >= 0.20)[0]
        c80 = np.where(curve >= 0.80)[0]
        if c20.size == 0 or c80.size == 0:
            continue
        i20 = int(c20[0])
        c80_after = c80[c80 >= i20]
        if c80_after.size == 0:
            continue
        i80 = int(c80_after[0])
        w = float(s_mm[i80] - s_mm[i20])
        if 0.0 <= w <= 2.0 * half_span_mm:
            widths.append(max(0.4, w))

    return float(np.median(widths)) if widths else 0.0


def _encloses_facial_cavities(comp_mask: np.ndarray, lab: np.ndarray, ppm: float) -> bool:
    """Return True if comp_mask encloses >= 2 small dark internal cavities (facial eyes/features)."""
    ys, xs = np.where(comp_mask)
    if ys.size == 0:
        return False
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub_m = comp_mask[y0:y1, x0:x1]
    L_sub = lab[y0:y1, x0:x1, 0]
    L_med = float(np.median(L_sub[sub_m]))
    if L_med < 45.0:
        return False
    # Check both mask holes AND internal dark blobs strictly inside eroded interior
    inner = _padded_edt(sub_m) >= max(1.0, 1.0 * ppm)
    dark_in = inner & (L_sub < min(36.0, L_med - 22.0))
    if not dark_in.any():
        return False
    ppm2 = ppm * ppm
    n_c, _, st_c, _ = cv2.connectedComponentsWithStats(dark_in.astype(np.uint8), connectivity=8)
    small_cavs = sum(
        1
        for cid in range(1, n_c)
        if 0.25 <= (float(st_c[cid, cv2.CC_STAT_AREA]) / ppm2) <= 18.0
    )
    return small_cavs >= 2


def should_step_offset(
    comp_mask: np.ndarray,
    layer_idx: int,
    colors_b2f: Sequence[Any],
    source_rgb: np.ndarray,
    ppm: float,
    veto_info: Optional[Dict[str, Any]] = None,
    n_layers: Optional[int] = None,
    min_area_mm2: float = 180.0,
    min_diam_mm: float = 10.0,
    max_r_ortho: float = 0.62,
    min_score: float = 0.55,
) -> Tuple[bool, Dict[str, Any]]:
    """Classify whether visible component comp_mask on layer_idx qualifies for selective stepped-contour relief."""
    H, W = comp_mask.shape
    ppm_f = max(float(ppm), 1e-3)
    ppm2 = ppm_f * ppm_f
    n_tot = int(n_layers) if n_layers is not None else len(colors_b2f)
    k = int(layer_idx)

    if k <= 0 or k >= len(colors_b2f):
        return False, {"eligible": False, "veto_reason": "base_layer", "score": 0.0}

    vi = veto_info if veto_info is not None else compute_depth_veto_mask(source_rgb, ppm_f)
    lab = vi.get("lab")
    if lab is None or lab.shape[:2] != (H, W):
        src_al = source_rgb if source_rgb.shape[:2] == (H, W) else cv2.resize(source_rgb, (W, H), interpolation=cv2.INTER_AREA)
        lab = _rgb_to_lab(src_al)
    sal = vi.get("saliency_map")
    if sal is None or sal.shape != (H, W):
        sal = _compute_local_saliency(lab, ppm_f)

    # V4: Small / slender props
    area_mm2 = float(comp_mask.sum()) / ppm2
    d_max_mm = 2.0 * float(_padded_edt(comp_mask).max()) / ppm_f if comp_mask.any() else 0.0
    if area_mm2 < min_area_mm2 or d_max_mm < min_diam_mm:
        return False, {
            "eligible": False,
            "veto_reason": "V4_small_slender",
            "area_mm2": round(area_mm2, 1),
            "d_max_mm": round(d_max_mm, 2),
            "score": 0.0,
        }

    # Helper: veto component if it substantially overlaps a veto zone (or touches it for non-background forms);
    # massive backdrop slabs that only graze a veto halo at one edge remain eligible and are masked by v_ok_base.
    comp_px = max(float(comp_mask.sum()), 1.0)
    def _hits_veto(vmask: Optional[np.ndarray]) -> bool:
        if vmask is None or vmask.shape != (H, W):
            return False
        ov = float((comp_mask & vmask).sum())
        if ov <= 0.0:
            return False
        return (area_mm2 < 1800.0) or ((ov / comp_px) >= 0.06)

    # V1: Text & Pen zones
    if _hits_veto(vi.get("v1_text_pen")):
        return False, {"eligible": False, "veto_reason": "V1_text_pen", "score": 0.0}

    # V2: Faces, eyes & high-detail portraits
    if _hits_veto(vi.get("v2_faces_eyes")):
        return False, {"eligible": False, "veto_reason": "V2_face_eye", "score": 0.0}

    # V3a: Class-A apertures
    if _hits_veto(vi.get("v3_apertures")):
        return False, {"eligible": False, "veto_reason": "V3_aperture", "score": 0.0}

    # Geometry & V2b portrait-cavity check + V3b rectilinear check
    r_ortho, perim_mm, circ, int_pts, int_nrm = _interior_contour_geometry(comp_mask, ppm_f)
    mean_sal = float(sal[comp_mask].mean()) if comp_mask.any() else 0.0
    if circ >= 0.42 and mean_sal >= 0.55 and _encloses_facial_cavities(comp_mask, lab, ppm_f):
        return False, {"eligible": False, "veto_reason": "V2_portrait_cavities", "score": 0.0}
    if r_ortho >= max_r_ortho:
        return False, {
            "eligible": False,
            "veto_reason": "V3_rectilinear",
            "r_ortho": round(r_ortho, 3),
            "score": 0.0,
        }

    # V5: Color / Hue clash against backing layer k - 1
    lab_k = _color_to_lab(colors_b2f[k])
    lab_prev = _color_to_lab(colors_b2f[k - 1])
    dE_step = float(np.linalg.norm(lab_k - lab_prev))
    if not (8.0 <= dE_step <= 42.0):
        return False, {
            "eligible": False,
            "veto_reason": "V5_color_contrast",
            "dE_step": round(dE_step, 2),
            "score": 0.0,
        }
    c_k = float(math.hypot(float(lab_k[1]), float(lab_k[2])))
    c_p = float(math.hypot(float(lab_prev[1]), float(lab_prev[2])))
    if c_k >= 14.0 and c_p >= 14.0:
        h_k = math.degrees(math.atan2(float(lab_k[2]), float(lab_k[1])))
        h_p = math.degrees(math.atan2(float(lab_prev[2]), float(lab_prev[1])))
        dh = abs(h_k - h_p) % 360.0
        dh = min(dh, 360.0 - dh)
        if dh > 55.0:
            return False, {
                "eligible": False,
                "veto_reason": "V5_hue_clash",
                "delta_hue_deg": round(dh, 1),
                "score": 0.0,
            }

    # Sculptural Eligibility Score E_step(C)
    w_ramp_mm = _measure_boundary_ramp_width_mm(lab, int_pts, int_nrm, ppm_f)
    f_span = float(np.clip(perim_mm / 60.0, 0.0, 1.0))
    f_grad = float(np.clip((w_ramp_mm - 1.0) / 2.5, 0.0, 1.0))
    f_org = float(np.clip((max_r_ortho - r_ortho) / 0.45, 0.0, 1.0))
    f_env = 1.0 if (0 < k < n_tot - 1) else 0.55
    score = 0.30 * f_span + 0.35 * f_grad + 0.25 * f_org + 0.10 * f_env
    step_mm = float(np.clip(2.2 + 1.4 * f_grad, 2.2, 3.6))
    eligible = score >= float(min_score)

    return eligible, {
        "eligible": bool(eligible),
        "veto_reason": None if eligible else "low_score",
        "score": round(score, 3),
        "f_span": round(f_span, 3),
        "f_grad": round(f_grad, 3),
        "f_org": round(f_org, 3),
        "f_env": round(f_env, 3),
        "r_ortho": round(r_ortho, 3),
        "w_ramp_mm": round(w_ramp_mm, 2),
        "step_mm": round(step_mm, 2),
        "area_mm2": round(area_mm2, 1),
        "d_max_mm": round(d_max_mm, 2),
        "dE_step": round(dE_step, 2),
    }


def _pick_midpoint_swatch(
    col_a: Any,
    col_b: Any,
    swatch_palette: Optional[Sequence[Tuple[str, str]]] = None,
    min_de: float = 8.0,
    *,
    palette_locked: bool = False,
    custom_palette: Optional[Sequence[str]] = None,
    used_colors: Optional[Sequence[Any]] = None,
) -> Optional[str]:
    """Select nearest physical swatch to the CIELAB midpoint of col_a and col_b (strictly within custom_palette when locked)."""
    if palette_locked:
        owned = [normalize_hex_color(str(h)) for h in (custom_palette or ()) if isinstance(h, str) and h.strip()]
        if not owned:
            return None
        swatch_palette = [(f"Owned_{i}", hx) for i, hx in enumerate(owned)]
    elif swatch_palette is None:
        from .cardstock_swatches_v2 import CARDSTOCK_72
        swatch_palette = CARDSTOCK_72
    used_norm = set()
    if not palette_locked and used_colors:
        for uc in used_colors:
            try:
                used_norm.add(normalize_hex_color(str(uc)))
            except Exception:
                pass
    la = _color_to_lab(col_a)
    lb = _color_to_lab(col_b)
    mid = 0.5 * (la + lb)
    max_end_a = max(float(la[1]), float(lb[1]))
    block_pink_excursion = max_end_a <= 3.5
    best_hex = None
    best_dist = 1e9
    req_de = max(float(RAMP_INTRA_MIN_DE), float(min_de))
    for _name, hx in swatch_palette:
        try:
            hx_n = normalize_hex_color(str(hx))
        except Exception:
            hx_n = str(hx).strip().upper()
        if hx_n in used_norm:
            continue
        lc = _color_to_lab(hx)
        if block_pink_excursion and float(lc[1]) > max_end_a + 3.2:
            continue
        da = float(np.linalg.norm(lc - la))
        db = float(np.linalg.norm(lc - lb))
        if da < req_de or db < req_de:
            continue
        dm = float(np.linalg.norm(lc - mid))
        if dm < best_dist:
            best_dist = dm
            best_hex = hx
    return best_hex


def apply_selective_stepped_relief(
    masks_b2f: Sequence[np.ndarray],
    colors_b2f: Sequence[Any],
    source_rgb: np.ndarray,
    ppm: float,
    veto_info: Optional[Dict[str, Any]] = None,
    outer_frame_mask: Optional[np.ndarray] = None,
    allow_spare_layers: bool = False,
    max_total_layers: Optional[int] = None,
    swatch_palette: Optional[Sequence[Tuple[str, str]]] = None,
    min_score: float = 0.55,
    *,
    palette_locked: bool = False,
    custom_palette: Optional[Sequence[str]] = None,
    ramp_groups_b2f: Optional[Sequence[Optional[str]]] = None,
    max_spare_layers: int = 2,
) -> Tuple[List[np.ndarray], List[Any], Dict[str, Any]]:
    """Apply selective Mode-I contour echoes (0 extra layers) or Mode-II spare terraces strictly away from veto zones."""
    out_masks = [np.asarray(m, dtype=bool).copy() for m in masks_b2f]
    out_colors = list(colors_b2f)
    n_layers = len(out_masks)
    if n_layers < 2:
        return out_masks, out_colors, {"applied_steps": 0, "added_layers": 0, "overflow_px": 0, "evaluations": []}

    H, W = out_masks[0].shape
    ppm_f = max(float(ppm), 1e-3)
    glow_cut_sr = (out_masks[0] & (~out_masks[1])) if len(out_masks) >= 2 else np.zeros((H, W), dtype=bool)
    src_aligned = (
        source_rgb
        if source_rgb.shape[:2] == (H, W)
        else cv2.resize(source_rgb, (W, H), interpolation=cv2.INTER_AREA)
    )
    vi = veto_info if veto_info is not None else compute_depth_veto_mask(src_aligned, ppm_f)

    # Non-veto spatial envelope & strict outer mat frame clip (0 px overflow outside outer mat frame!)
    veto_dil = (
        cv2.dilate(vi["veto_mask"].astype(np.uint8), _disk_kernel(3.5 * ppm_f)) > 0
        if vi["veto_mask"].any()
        else np.zeros((H, W), dtype=bool)
    )
    frame_clip = (
        out_masks[0] & np.asarray(outer_frame_mask, dtype=bool)
        if (outer_frame_mask is not None and outer_frame_mask.shape == (H, W))
        else out_masks[0].copy()
    )
    v_ok_base = (~veto_dil) & frame_clip

    k_cusp = _disk_kernel(max(1.0, 0.85 * ppm_f))
    k_open_peel = _disk_kernel(0.84 * ppm_f)
    k_flush = _disk_kernel(max(1.0, 0.85 * ppm_f))
    k_3x3 = np.ones((3, 3), dtype=np.uint8)

    # Evaluate visible components across all interior layers k = N-1 .. 1
    occ_above = np.zeros((H, W), dtype=bool)
    evaluations: List[Dict[str, Any]] = []
    mode2_cands: List[Tuple[float, int, np.ndarray, float]] = []
    applied_mode1 = 0

    for k in range(n_layers - 1, 0, -1):
        vis_k = out_masks[k] & (~occ_above)
        occ_above |= out_masks[k]
        if not vis_k.any():
            continue
        n_cc, cc, _st, _ = cv2.connectedComponentsWithStats(vis_k.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            comp = cc == cid
            elig, info = should_step_offset(
                comp, k, out_colors, src_aligned, ppm_f, veto_info=vi, n_layers=n_layers, min_score=min_score
            )
            evaluations.append({"layer_idx": k, "comp_id": cid, **info})
            if not elig:
                continue

            step_mm = float(info["step_mm"])
            mode2_cands.append((float(info["score"]), k, comp.copy(), step_mm))

            # Mode I (0 extra layers): expand flush segments of M_{k-1} inside M_{k-2} for k >= 2
            if k >= 2:
                # Boundary pixels of C where M_{k-1} is flush (< 0.85 mm margin)
                c_border = comp & (~(cv2.erode(comp.astype(np.uint8), k_3x3) > 0))
                near_outside_prev = cv2.dilate((~out_masks[k - 1]).astype(np.uint8), k_flush) > 0
                flush_arc = c_border & near_outside_prev
                if not flush_arc.any():
                    continue
                k_step = _disk_kernel(step_mm * ppm_f)
                echo_band = (
                    (cv2.dilate(flush_arc.astype(np.uint8), k_step) > 0)
                    & (cv2.dilate(comp.astype(np.uint8), k_step) > 0)
                    & out_masks[k - 2]
                    & v_ok_base
                )
                if not echo_band.any():
                    continue
                trial = out_masks[k - 1] | echo_band
                # 0.85 mm cusp filleting keeps zero <45 deg concave hairpins, clipped strictly to M_{k-2} & frame_clip
                trial_fil = cv2.morphologyEx(trial.astype(np.uint8), cv2.MORPH_CLOSE, k_cusp) > 0
                trial = (trial | (trial_fil & out_masks[k - 2] & v_ok_base)) & out_masks[k - 2] & frame_clip
                if glow_cut_sr.any():
                    trial &= ~glow_cut_sr
                trial |= out_masks[k]  # Preserve strict monotone nesting M_{k-1} >= M_k
                if _is_peel_safe_single_cc(trial, ppm_f, k_open_peel, check_edt=False):
                    out_masks[k - 1] = trial
                    applied_mode1 += 1

    # Mode II (optional spare-slot intermediate terraces when layer budget permits)
    added_layers = 0
    if allow_spare_layers and max_total_layers is not None and len(out_masks) < int(max_total_layers):
        spare = min(max(1, int(max_spare_layers)), int(max_total_layers) - len(out_masks))
        mode2_cands.sort(key=lambda item: item[0], reverse=True)
        # Track layer index shifts as we insert new intermediate sheets
        inserts: List[Tuple[int, np.ndarray, str]] = []
        used_ks = set()
        for _score, k_orig, comp, step_mm in mode2_cands:
            if len(inserts) >= spare:
                break
            if k_orig in used_ks:
                continue
            rg_cur = ramp_groups_b2f[k_orig] if (ramp_groups_b2f and k_orig < len(ramp_groups_b2f)) else None
            rg_prev = ramp_groups_b2f[k_orig - 1] if (ramp_groups_b2f and k_orig - 1 < len(ramp_groups_b2f)) else None
            shared_ramp = bool(rg_cur and rg_prev and str(rg_cur).strip() == str(rg_prev).strip())
            mid_hex = _pick_midpoint_swatch(
                out_colors[k_orig - 1],
                out_colors[k_orig],
                swatch_palette=swatch_palette,
                min_de=(float(RAMP_INTRA_MIN_DE) if shared_ramp else 8.0),
                palette_locked=bool(palette_locked),
                custom_palette=custom_palette,
                used_colors=out_colors,
            )
            if mid_hex is None:
                continue
            k_step = _disk_kernel(step_mm * ppm_f)
            m_step = ((cv2.dilate(comp.astype(np.uint8), k_step) > 0) & out_masks[k_orig - 1] & v_ok_base) | out_masks[k_orig]
            m_step_fil = cv2.morphologyEx(m_step.astype(np.uint8), cv2.MORPH_CLOSE, k_cusp) > 0
            m_step = ((m_step | (m_step_fil & out_masks[k_orig - 1] & v_ok_base)) & out_masks[k_orig - 1] & frame_clip) | out_masks[k_orig]
            if glow_cut_sr.any():
                m_step &= ~glow_cut_sr
            if _is_peel_safe_single_cc(m_step, ppm_f, k_open_peel, check_edt=False):
                inserts.append((k_orig, m_step, mid_hex))
                used_ks.add(k_orig)
        # Insert from highest k downward so indices stay exact
        inserted_indices: List[int] = []
        for k_ins, m_step, mid_hex in sorted(inserts, key=lambda x: x[0], reverse=True):
            out_masks.insert(k_ins, m_step)
            out_colors.insert(k_ins, mid_hex)
            inserted_indices.append(int(k_ins))
            added_layers += 1

    overflow_px = sum(int((m & (~frame_clip)).sum()) for m in out_masks)
    return out_masks, out_colors, {
        "applied_steps": int(applied_mode1),
        "added_layers": int(added_layers),
        "inserted_indices": inserted_indices if allow_spare_layers and max_total_layers is not None and len(out_masks) != len(masks_b2f) else [],
        "overflow_px": int(overflow_px),
        "evaluations": evaluations,
    }


def apply_tonal_ramp_relief(
    masks_b2f: Sequence[np.ndarray],
    colors_b2f: Sequence[Any],
    source_rgb: np.ndarray,
    ppm: float,
    *,
    ramp_groups_b2f: Optional[Sequence[Optional[str]]] = None,
    outer_frame_mask: Optional[np.ndarray] = None,
    max_total_layers: Optional[int] = None,
    palette_locked: bool = False,
    custom_palette: Optional[Sequence[str]] = None,
    step_mm_range: Tuple[float, float] = (1.5, 3.0),
) -> Tuple[List[np.ndarray], List[Any], Dict[str, Any]]:
    """Apply 3-5 step tonal value-ramp contour stepping (1.5-3.0 mm peel-back, 0.85 mm cusp fillets) respecting palette lock."""
    out_masks = [np.asarray(m, dtype=bool).copy() for m in masks_b2f]
    out_colors = list(colors_b2f)
    if len(out_masks) < 2:
        return out_masks, out_colors, {"applied_steps": 0, "added_layers": 0, "ramp_peels": 0}

    # First run selective Mode-I/II relief with shared ramp_group dE = RAMP_INTRA_MIN_DE (4.5) and strict palette lock
    out_masks, out_colors, meta = apply_selective_stepped_relief(
        out_masks,
        out_colors,
        source_rgb,
        ppm,
        outer_frame_mask=outer_frame_mask,
        allow_spare_layers=bool(max_total_layers is not None and len(out_masks) < int(max_total_layers)),
        max_total_layers=max_total_layers,
        min_score=0.45,
        palette_locked=bool(palette_locked),
        custom_palette=custom_palette,
        ramp_groups_b2f=ramp_groups_b2f,
        max_spare_layers=4,
    )

    # Also ensure layers sharing a ramp_group maintain a clean >= 1.5..3.0 mm stepped contour reveal
    # with 0.85 mm cusp filleting so tonal ramps step visibly like topographic contour relief.
    H, W = out_masks[0].shape
    ppm_f = max(float(ppm), 1e-3)
    peel_step_mm = float(np.clip(0.5 * (step_mm_range[0] + step_mm_range[1]), 1.5, 3.0))
    k_step = _disk_kernel(peel_step_mm * ppm_f)
    k_cusp = _disk_kernel(0.85 * ppm_f)
    k_open = _disk_kernel(0.62 * ppm_f)
    frame_clip = (
        out_masks[0] & np.asarray(outer_frame_mask, dtype=bool)
        if (outer_frame_mask is not None and outer_frame_mask.shape == (H, W))
        else out_masks[0].copy()
    )

    glow_cut_tr = (out_masks[0] & (~out_masks[1])) if len(out_masks) >= 2 else np.zeros((H, W), dtype=bool)
    ramp_peels = 0
    if ramp_groups_b2f and len(ramp_groups_b2f) == len(masks_b2f) and len(out_masks) == len(masks_b2f):
        for k in range(len(out_masks) - 1, 1, -1):
            rg_k = ramp_groups_b2f[k]
            rg_p = ramp_groups_b2f[k - 1]
            if not rg_k or not rg_p or str(rg_k).strip() != str(rg_p).strip():
                continue
            vis_k = out_masks[k]
            if not vis_k.any():
                continue
            echo = (cv2.dilate(vis_k.astype(np.uint8), k_step) > 0) & out_masks[k - 2] & frame_clip
            cand = (out_masks[k - 1] | echo) & out_masks[k - 2] & frame_clip
            cand_fil = cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, k_cusp) > 0
            cand = ((cand | (cand_fil & out_masks[k - 2] & frame_clip)) & out_masks[k - 2] & frame_clip) | vis_k
            if glow_cut_tr.any():
                cand &= ~glow_cut_tr
            if np.any(cand ^ out_masks[k - 1]) and _is_peel_safe_single_cc(cand, ppm_f, k_open, check_edt=False):
                out_masks[k - 1] = cand
                ramp_peels += 1

    meta["ramp_peels"] = int(ramp_peels)
    return out_masks, out_colors, meta
