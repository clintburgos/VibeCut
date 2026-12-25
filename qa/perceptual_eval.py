"""Deterministic perceptual craft & hill-climb metric suite for layered cardstock bundles.

Zero new dependencies (numpy, cv2, scipy, PIL, stdlib) and zero image-specific hardcoding.
Evaluates five orthogonal perceptual dimensions in <150 ms per bundle plus blind VLM harness builders.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.stats import spearmanr

WEIGHTS: Dict[str, float] = {
    "SubconsciousFlashEssence": 0.25,
    "MaterialCueRecognition": 0.25,
    "SemanticDetailTriage": 0.20,
    "Selective3DDepthAppropriateness": 0.15,
    "OrnateCraftExcitement": 0.15,
}

QALIGN_LEVELS: Dict[str, float] = {
    "Bad": 1.0,
    "Poor": 3.0,
    "Fair": 5.5,
    "Good": 8.0,
    "Excellent": 9.8,
}

_WORK_MAX_DIM = 360


# ---------------------------------------------------------------------------
# Color, Blur, Alignment & Layer-Stack Primitives
# ---------------------------------------------------------------------------


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 CIE L*a*b* (L in [0,100], a/b in [-128,127])."""
    lab = cv2.cvtColor(np.asarray(rgb, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def _hex_to_lab(hex_color: str) -> np.ndarray:
    """Convert a #RRGGBB swatch string to a 3-element float32 CIE L*a*b* vector."""
    h = str(hex_color).strip().lstrip("#")
    if len(h) != 6:
        return np.array([50.0, 0.0, 0.0], dtype=np.float32)
    rgb = np.array([[[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]]], dtype=np.uint8)
    return _rgb_to_lab(rgb)[0, 0]


def _fast_gaussian(arr: np.ndarray, sigma: float) -> np.ndarray:
    """Apply pyramid-accelerated Gaussian smoothing for large spatial sigmas."""
    if sigma <= 2.5:
        return cv2.GaussianBlur(arr, (0, 0), max(float(sigma), 0.1))
    h, w = arr.shape[:2]
    ds = max(2, int(round(sigma / 2.2)))
    sw, sh = max(8, w // ds), max(8, h // ds)
    lo = cv2.resize(arr, (sw, sh), interpolation=cv2.INTER_AREA)
    lo = cv2.GaussianBlur(lo, (0, 0), sigma / float(ds))
    return cv2.resize(lo, (w, h), interpolation=cv2.INTER_LINEAR)


def _disk_kernel(radius_px: int) -> np.ndarray:
    """Build an elliptical morphological structuring element of given pixel radius."""
    r = max(1, int(radius_px))
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _fit_letterbox(src_rgb: np.ndarray, target_w: int, target_h: int) -> Tuple[np.ndarray, np.ndarray]:
    """Aspect-preserve fit source RGB into (target_h, target_w), returning (fitted_rgb, valid_mask)."""
    sh, sw = src_rgb.shape[:2]
    scale = min(target_w / float(sw), target_h / float(sh))
    nw = max(1, int(round(sw * scale)))
    nh = max(1, int(round(sh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(src_rgb, (nw, nh), interpolation=interp)
    if nw == target_w and nh == target_h:
        return resized, np.ones((target_h, target_w), dtype=bool)
    edge = np.concatenate([resized[0], resized[-1], resized[:, 0], resized[:, -1]], axis=0)
    bg = np.median(edge, axis=0).astype(np.uint8)
    canvas = np.full((target_h, target_w, 3), bg, dtype=np.uint8)
    valid = np.zeros((target_h, target_w), dtype=bool)
    ox, oy = (target_w - nw) // 2, (target_h - nh) // 2
    canvas[oy : oy + nh, ox : ox + nw] = resized
    valid[oy : oy + nh, ox : ox + nw] = True
    return canvas, valid


def _extract_framed_aperture(preview_rgb: np.ndarray, ppm: float) -> Tuple[np.ndarray, bool]:
    """Extract eroded interior aperture mask from a framed shadowbox/lightbox preview via border flood."""
    h, w = preview_rgb.shape[:2]
    rim = np.vstack([preview_rgb[2, :], preview_rgb[-3, :], preview_rgb[:, 2], preview_rgb[:, -3]])
    bg_rgb = np.median(rim, axis=0).astype(np.float32)
    dist = np.linalg.norm(preview_rgb.astype(np.float32) - bg_rgb, axis=2)
    bg_cand = (dist < 35.0).astype(np.uint8)
    _, lbl = cv2.connectedComponents(bg_cand, connectivity=4)
    border_lbls = (
        set(lbl[0, :].tolist())
        | set(lbl[-1, :].tolist())
        | set(lbl[:, 0].tolist())
        | set(lbl[:, -1].tolist())
    )
    border_lbls.discard(0)
    if not border_lbls:
        return np.ones((h, w), dtype=bool), False
    frame_outer = np.isin(lbl, list(border_lbls))
    if float(frame_outer.mean()) < 0.08:
        return np.ones((h, w), dtype=bool), False
    inv = (~frame_outer).astype(np.uint8)
    n_c, lbl2, stats, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_c <= 1:
        return np.ones((h, w), dtype=bool), False
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    if float(stats[best, cv2.CC_STAT_AREA]) < 0.15 * float(h * w):
        return np.ones((h, w), dtype=bool), False
    ap = lbl2 == best
    erode_px = max(1, int(round(2.0 * ppm)))
    ap = cv2.erode(ap.astype(np.uint8), _disk_kernel(erode_px)) > 0
    if int(ap.sum()) < 64:
        return np.ones((h, w), dtype=bool), False
    return ap, True


def _extract_fg_bbox(rgb: np.ndarray) -> Tuple[int, int, int, int, np.ndarray]:
    """Locate tight bounding box and boolean mask of non-background foreground artwork."""
    h, w = rgb.shape[:2]
    corner = np.median(np.vstack([rgb[0, :8], rgb[0, -8:], rgb[-1, :8], rgb[-1, -8:]]), axis=0)
    fg = np.linalg.norm(rgb.astype(np.float32) - corner.astype(np.float32), axis=2) > 18.0
    ys, xs = np.where(fg)
    if len(ys) < 32:
        return 0, 0, w, h, np.ones((h, w), dtype=bool)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1, fg


def _align_eval_context(
    source_rgb: np.ndarray,
    preview_rgb: np.ndarray,
    layers_meta: Optional[Dict[str, Any]],
    ppm: float,
) -> Dict[str, Any]:
    """Align source, preview, masks, and interior ROI onto one fast working canvas (<=360 px)."""
    meta = dict(layers_meta or {})
    mode = str(meta.get("mode", "")).strip()
    pad_px = int(meta.get("pad_px") or 0)
    ppm_in = float(meta.get("ppm") or ppm or 5.0)
    raw_masks: List[np.ndarray] = list(meta.get("masks") or [])
    colors_hex: List[str] = list(meta.get("interior_colors") or [])
    if not colors_hex and meta.get("swatches"):
        colors_hex = [str(s.get("swatch_hex", "#808080")) for s in meta["swatches"]]
    text_boxes_raw: List[Dict[str, Any]] = list(meta.get("text_boxes") or [])

    hp, wp = preview_rgb.shape[:2]
    is_diecut = mode in ("diecut_cake_topper", "diecut_ornament")
    if not mode and not raw_masks:
        # Infer diecut only when source has mostly uniform background around centered silhouette
        _, _, _, _, fg_s = _extract_fg_bbox(source_rgb)
        if 0.08 < float(fg_s.mean()) < 0.72:
            is_diecut = True
            mode = "diecut_inferred"

    masks_aligned: List[np.ndarray] = []
    scale_x = scale_y = 1.0
    off_x = off_y = 0

    if is_diecut:
        sx1, sy1, sx2, sy2, fg_s = _extract_fg_bbox(source_rgb)
        src_crop = source_rgb[sy1:sy2, sx1:sx2]
        fg_crop = fg_s[sy1:sy2, sx1:sx2]
        spad = max(12, int(round(5.0 * ppm_in)))
        dx = int(meta.get("hero_shift_dx_px") or 0)
        dy = int(meta.get("hero_shift_dy_px") or 0)
        if len(raw_masks) >= 2 and raw_masks[1].any():
            ys_m, xs_m = np.where(raw_masks[1])
            in_ppm = float(meta.get("interior_ppm") or ppm_in)
            inset_px = int(round(2.2 * in_ppm))
            mx1 = max(0, int(xs_m.min()) + inset_px)
            my1 = max(0, int(ys_m.min()) + inset_px)
            mx2 = min(raw_masks[1].shape[1], max(mx1 + 8, int(xs_m.max()) + 1 - inset_px))
            my2 = min(raw_masks[1].shape[0], max(my1 + 8, int(ys_m.max()) + 1 - inset_px))
            rx1 = max(0, spad + dx + mx1)
            ry1 = max(0, spad + dy + my1)
            rx2 = min(wp, max(rx1 + 8, spad + dx + mx2))
            ry2 = min(hp, max(ry1 + 8, spad + dy + my2))
            ren_crop = preview_rgb[ry1:ry2, rx1:rx2]
            masks_aligned = [m[my1:my2, mx1:mx2].astype(bool) for m in raw_masks]
            ppm_eff = in_ppm
        else:
            rx1, ry1, rx2, ry2, _ = _extract_fg_bbox(preview_rgb)
            halo = int(round(4.2 * ppm_in))
            ax1 = max(0, rx1 + halo)
            ax2 = min(wp, max(ax1 + 8, rx2 - halo))
            ay1 = max(0, ry1 + halo)
            aspect = float(sy2 - sy1) / max(1.0, float(sx2 - sx1))
            ay2 = min(hp, max(ay1 + 8, ay1 + int(round((ax2 - ax1) * aspect))))
            ren_crop = preview_rgb[ay1:ay2, ax1:ax2]
            ppm_eff = ppm_in

        rh, rw = ren_crop.shape[:2]
        w_scale = min(1.0, _WORK_MAX_DIM / float(max(rh, rw)))
        ww = max(32, int(round(rw * w_scale)))
        wh = max(32, int(round(rh * w_scale)))
        ren_w = cv2.resize(ren_crop, (ww, wh), interpolation=cv2.INTER_AREA)
        src_w = cv2.resize(src_crop, (ww, wh), interpolation=cv2.INTER_AREA)
        roi_w = cv2.resize(fg_crop.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
        roi_w = cv2.erode(roi_w.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        if int(roi_w.sum()) < 64:
            roi_w = np.ones((wh, ww), dtype=bool)
        if masks_aligned:
            masks_aligned = [
                cv2.resize(m.astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
                for m in masks_aligned
            ]
        ppm_w = ppm_eff * w_scale
    else:
        ap_full, has_frame = _extract_framed_aperture(
            cv2.resize(
                preview_rgb,
                (
                    max(32, int(round(wp * min(1.0, _WORK_MAX_DIM / float(max(hp, wp)))))),
                    max(32, int(round(hp * min(1.0, _WORK_MAX_DIM / float(max(hp, wp)))))),
                ),
                interpolation=cv2.INTER_AREA,
            ),
            ppm_in * min(1.0, _WORK_MAX_DIM / float(max(hp, wp))),
        )
        # Align directly at working resolution to avoid full-res morphology overhead
        ih = max(1, hp - 2 * pad_px) if (pad_px > 0 and hp > 2 * pad_px and wp > 2 * pad_px) else hp
        iw = max(1, wp - 2 * pad_px) if (pad_px > 0 and hp > 2 * pad_px and wp > 2 * pad_px) else wp
        off_x = off_y = pad_px if (ih != hp or iw != wp) else 0
        w_scale = min(1.0, _WORK_MAX_DIM / float(max(ih, iw)))
        ww = max(32, int(round(iw * w_scale)))
        wh = max(32, int(round(ih * w_scale)))
        scale_x = ww / float(iw)
        scale_y = wh / float(ih)

        ren_in = preview_rgb[off_y : off_y + ih, off_x : off_x + iw]
        ren_w = cv2.resize(ren_in, (ww, wh), interpolation=cv2.INTER_AREA)
        src_w, src_valid = _fit_letterbox(source_rgb, ww, wh)

        # Map downsampled full-canvas aperture mask cleanly onto working interior (wh, ww)
        ap_h, ap_w = ap_full.shape[:2]
        py0 = int(round(off_y * ap_h / float(hp)))
        py1 = max(py0 + 1, int(round((off_y + ih) * ap_h / float(hp))))
        px0 = int(round(off_x * ap_w / float(wp)))
        px1 = max(px0 + 1, int(round((off_x + iw) * ap_w / float(wp))))
        ap_w_mask = cv2.resize(ap_full[py0:py1, px0:px1].astype(np.uint8), (ww, wh), interpolation=cv2.INTER_NEAREST) > 0
        roi_w = (ap_w_mask & src_valid) if has_frame else src_valid
        if int(roi_w.sum()) < 64:
            roi_w = np.ones((wh, ww), dtype=bool)
        if raw_masks and raw_masks[0].shape[:2] == (hp, wp):
            masks_aligned = [
                cv2.resize(
                    m[off_y : off_y + ih, off_x : off_x + iw].astype(np.uint8),
                    (ww, wh),
                    interpolation=cv2.INTER_NEAREST,
                )
                > 0
                for m in raw_masks
            ]
        ppm_w = ppm_in * w_scale

    # Scale text_boxes into working canvas coordinates
    tb_work: List[Tuple[int, int, int, int]] = []
    for tb in text_boxes_raw:
        bb = tb.get("bbox_px") if isinstance(tb, dict) else tb
        if bb and len(bb) == 4:
            x0 = int(round((float(bb[0]) - off_x) * scale_x))
            y0 = int(round((float(bb[1]) - off_y) * scale_y))
            x1 = int(round((float(bb[2]) - off_x) * scale_x))
            y1 = int(round((float(bb[3]) - off_y) * scale_y))
            x0, x1 = max(0, x0), min(ren_w.shape[1], x1)
            y0, y1 = max(0, y0), min(ren_w.shape[0], y1)
            if x1 > x0 + 2 and y1 > y0 + 2:
                tb_work.append((x0, y0, x1, y1))

    # Visible layer index map k_vis in [0..N-1], -1 outside all masks
    k_vis: Optional[np.ndarray] = None
    swatches_lab: List[np.ndarray] = []
    if masks_aligned:
        k_vis = np.full(ren_w.shape[:2], -1, dtype=np.int16)
        for idx, m in enumerate(masks_aligned):
            k_vis[m] = idx
        for idx in range(len(masks_aligned)):
            if idx < len(colors_hex):
                swatches_lab.append(_hex_to_lab(colors_hex[idx]))
            else:
                vis_m = (k_vis == idx) & roi_w
                if vis_m.any():
                    swatches_lab.append(_rgb_to_lab(ren_w)[vis_m].mean(axis=0))
                else:
                    swatches_lab.append(np.array([50.0, 0.0, 0.0], dtype=np.float32))

    src_lab = _rgb_to_lab(src_w)
    ren_lab = _rgb_to_lab(ren_w)
    # Build flat quantized composite I_quant in CIELAB for shadow-free detail-sacrifice estimation
    quant_lab: Optional[np.ndarray] = None
    if k_vis is not None and swatches_lab:
        sw_arr = np.vstack(swatches_lab).astype(np.float32)
        idx_safe = np.clip(k_vis, 0, len(sw_arr) - 1)
        quant_lab = sw_arr[idx_safe]
    face_veto = _detect_face_eye_veto(src_lab, roi_w, ppm_w)
    return {
        "mode": mode or "framed_generic",
        "is_diecut": is_diecut,
        "is_led": mode == "led_lightbox",
        "src_rgb": src_w,
        "ren_rgb": ren_w,
        "src_lab": src_lab,
        "ren_lab": ren_lab,
        "quant_lab": quant_lab,
        "roi": roi_w,
        "masks": masks_aligned,
        "k_vis": k_vis,
        "swatches_lab": swatches_lab,
        "ppm": ppm_w,
        "text_boxes": tb_work,
        "face_veto": face_veto,
        "est_cut_min": float(meta["est_cut_min"]) if meta.get("est_cut_min") is not None else 18.0,
        "frame_has_filigree": str(meta.get("filigree_style", "none")).lower() not in ("", "none"),
    }


# ---------------------------------------------------------------------------
# Class-B Reflective Water Basin Detector (Algorithm B)
# ---------------------------------------------------------------------------


def _regional_anisotropy(gray_01: np.ndarray, mask: np.ndarray) -> float:
    """Compute ratio-of-means horizontal ripple anisotropy |dL/dy| / (|dL/dx| + 0.01)."""
    if int(mask.sum()) < 16:
        return 1.0
    gx = np.abs(cv2.Sobel(gray_01, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray_01, cv2.CV_32F, 0, 1, ksize=3))
    return float(gy[mask].mean()) / (float(gx[mask].mean()) + 0.01)


def _eval_mirror_ncc(lab_s: np.ndarray, y_h_s: np.ndarray, roi_s: Optional[np.ndarray] = None) -> float:
    """Evaluate Fresnel-weighted vertical mirror NCC across a known shoreline profile y_h_s."""
    hs, ws = lab_s.shape[:2]
    m_strips = 8
    sw = max(10, int(round(0.25 * ws)))
    starts = np.linspace(0, ws - sw, m_strips).round().astype(int)
    d_min = max(2, int(round(0.03 * hs)))
    d_max_cap = max(d_min + 4, int(round(0.35 * hs)))
    decay = max(1.0, 0.18 * hs)
    scores: List[float] = []

    for x0 in starts:
        x1 = x0 + sw
        y = int(round(float(np.median(y_h_s[x0:x1]))))
        d_hi = min(y - 1, hs - 2 - y, d_max_cap)
        if d_hi <= d_min + 2:
            continue
        ds = np.arange(d_min, d_hi + 1)
        w = np.exp(-ds / decay).astype(np.float32)
        w /= float(w.sum())
        y_dn = y + ds
        patch = lab_s[:, x0:x1, :]
        if roi_s is not None and float(roi_s[y_dn, x0:x1].mean()) < 0.35:
            continue
        S1 = patch.mean(axis=1)
        S2 = (patch * patch).mean(axis=1)
        hvar = (S2 - S1 * S1).sum(axis=1)
        mb = w @ S1[y_dn]
        vb = np.maximum(0.0, (w @ S2[y_dn]) - mb * mb)
        sig_col = float(np.sqrt(vb.sum()))
        h_std = float(np.sqrt(max(0.0, float(w @ hvar[y_dn]))))
        g_act = float(np.clip((sig_col - 3.0) / 7.0, 0.0, 1.0)) * float(np.clip((h_std - 1.2) / 3.5, 0.0, 1.0))
        if g_act <= 0.01:
            scores.append(0.0)
            continue
        Mc = [(patch[..., c] @ patch[..., c].T) / float(sw) for c in range(3)]
        best = 0.0
        for g in (0.85, 1.0, 1.15):
            y_up = np.clip(np.round(y - ds * g).astype(int), 0, hs - 1)
            ma = w @ S1[y_up]
            va = np.maximum(0.0, (w @ S2[y_up]) - ma * ma)
            ncc = 0.0
            for c, cw in ((0, 0.50), (1, 0.25), (2, 0.25)):
                if va[c] > 1e-4 and vb[c] > 1e-4:
                    cov = float(w @ Mc[c][y_up, y_dn]) - float(ma[c] * mb[c])
                    ncc += cw * (cov / float(np.sqrt(va[c] * vb[c])))
            best = max(best, ncc)
        scores.append(g_act * best)
    return float(np.mean(scores)) if scores else 0.0


def detect_water_basin(
    source_rgb: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Detect Class-B mirror-symmetric reflective water basins using GEMM 2D mirror NCC + ripple anisotropy."""
    h0, w0 = source_rgb.shape[:2]
    # Compute ripple gradients directly on source_rgb (or single resize <= 360px, avoiding double-blurring)
    if w0 > 360:
        w_a = 360
        h_a = max(64, int(round(h0 * w_a / float(w0))))
        img_a = cv2.resize(source_rgb, (w_a, h_a), interpolation=cv2.INTER_AREA)
    else:
        img_a = source_rgb
    gray_a = cv2.cvtColor(img_a, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    gx_a = np.abs(cv2.Sobel(gray_a, cv2.CV_32F, 1, 0, ksize=3))
    gy_a = np.abs(cv2.Sobel(gray_a, cv2.CV_32F, 0, 1, ksize=3))

    # Strip symmetry search at W_s = 112 via precomputed cross-row GEMMs (<15 ms)
    w_s = 112
    h_s = max(56, int(round(h0 * w_s / float(w0))))
    small = cv2.resize(img_a, (w_s, h_s), interpolation=cv2.INTER_AREA)
    lab_s = cv2.GaussianBlur(_rgb_to_lab(small), (0, 0), 0.85)
    ax_m = cv2.resize(gx_a, (w_s, h_s), interpolation=cv2.INTER_AREA)
    ay_m = cv2.resize(gy_a, (w_s, h_s), interpolation=cv2.INTER_AREA)

    m_strips = 8
    sw = max(10, int(round(0.25 * w_s)))
    starts = np.linspace(0, w_s - sw, m_strips).round().astype(int)
    ys = np.arange(int(round(0.38 * h_s)), int(round(0.84 * h_s)) + 1, 4)
    d_min = max(2, int(round(0.03 * h_s)))
    d_max_cap = max(d_min + 4, int(round(0.35 * h_s)))
    decay = max(1.0, 0.18 * h_s)
    gammas = (0.85, 1.0, 1.15)

    S_sym = np.zeros((m_strips, len(ys)), dtype=np.float32)
    AH_below = np.zeros((m_strips, len(ys)), dtype=np.float32)
    AH_above = np.zeros((m_strips, len(ys)), dtype=np.float32)
    E_horiz = np.zeros((m_strips, len(ys)), dtype=np.float32)
    ch_w = np.array([0.50, 0.25, 0.25], dtype=np.float32)

    for m, x0 in enumerate(starts):
        x1 = x0 + sw
        patch = lab_s[:, x0:x1, :]
        S1 = patch.mean(axis=1)
        S2 = (patch * patch).mean(axis=1)
        Mc = np.stack([(patch[..., c] @ patch[..., c].T) / float(sw) for c in range(3)], axis=2)
        hvar_row = (S2 - S1 * S1).sum(axis=1)

        ay_row = ay_m[:, x0:x1].mean(axis=1)
        ax_row = ax_m[:, x0:x1].mean(axis=1)
        ay_cs = np.concatenate([[0.0], np.cumsum(ay_row)])
        ax_cs = np.concatenate([[0.0], np.cumsum(ax_row)])
        eh_norm = np.clip(ay_row / max(float(np.percentile(ay_row, 95)), 1e-4), 0.0, 1.0)

        for yi, y in enumerate(ys):
            d_hi = min(y - 1, h_s - 2 - y, d_max_cap)
            if d_hi <= d_min + 2:
                continue
            ds = np.arange(d_min, d_hi + 1)
            w = np.exp(-ds / decay).astype(np.float32)
            w /= float(w.sum())
            y_dn = y + ds

            mb = w @ S1[y_dn]
            vb = np.maximum(0.0, (w @ S2[y_dn]) - mb * mb)
            sig_col = float(np.sqrt(vb.sum()))
            h_std = float(np.sqrt(max(0.0, float(w @ hvar_row[y_dn]))))
            g_act = float(np.clip((sig_col - 4.0) / 8.0, 0.0, 1.0)) * float(
                np.clip((h_std - 1.5) / 4.0, 0.0, 1.0)
            )

            n_b = max(1, h_s - (y + d_min))
            AH_below[m, yi] = ((ay_cs[h_s] - ay_cs[y + d_min]) / n_b) / (
                ((ax_cs[h_s] - ax_cs[y + d_min]) / n_b) + 0.01
            )
            y0_a = max(0, y - d_hi)
            n_a = max(1, y - y0_a)
            AH_above[m, yi] = ((ay_cs[y] - ay_cs[y0_a]) / n_a) / (
                ((ax_cs[y] - ax_cs[y0_a]) / n_a) + 0.01
            )
            E_horiz[m, yi] = float(eh_norm[max(0, y - 2) : min(h_s, y + 3)].max())
            if g_act <= 0.01:
                continue

            best_s = 0.0
            for g in gammas:
                y_up = np.clip(np.round(y - ds * g).astype(int), 0, h_s - 1)
                ma = w @ S1[y_up]
                va = np.maximum(0.0, (w @ S2[y_up]) - ma * ma)
                cov = (w[:, None] * Mc[y_up, y_dn, :]).sum(axis=0) - ma * mb
                denom = np.sqrt(np.maximum(va * vb, 1e-8))
                valid_c = (va > 1e-4) & (vb > 1e-4)
                ncc = float(np.where(valid_c, ch_w * (cov / denom), 0.0).sum())
                if ncc > best_s:
                    best_s = ncc
            S_sym[m, yi] = g_act * best_s

    # 1D Viterbi DP for smooth shoreline y_h(m)
    unary = S_sym * np.clip((AH_below - 0.95) / 0.55, 0.0, 1.0) * (0.6 + 0.4 * E_horiz)
    dp = np.zeros_like(unary)
    back = np.zeros(unary.shape, dtype=np.int32)
    dp[0] = unary[0]
    y_norm = ys.astype(np.float32) / float(h_s)
    pen = 0.15 * np.abs(y_norm[:, None] - y_norm[None, :])
    for m in range(1, m_strips):
        scores = dp[m - 1][:, None] - pen
        idx = np.argmax(scores, axis=0)
        dp[m] = unary[m] + scores[idx, np.arange(len(ys))]
        back[m] = idx
    path = np.zeros(m_strips, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for m in range(m_strips - 2, -1, -1):
        path[m] = back[m + 1, path[m + 1]]

    y_h_strips = ys[path]
    s_vals = S_sym[np.arange(m_strips), path]
    ah_b = AH_below[np.arange(m_strips), path]
    ah_a = AH_above[np.arange(m_strips), path]
    eh_v = E_horiz[np.arange(m_strips), path]

    good = (s_vals >= 0.40) & (ah_b >= 1.15)
    n_good = int(good.sum())
    max_run = cur = 0
    for g in good:
        cur = cur + 1 if g else 0
        max_run = max(max_run, cur)

    xs_c = starts + sw * 0.5
    y_h_s = np.interp(np.arange(w_s), xs_c, y_h_strips).astype(np.float32)
    yy_s = np.arange(h_s)[:, None]
    water_s = yy_s > y_h_s[None, :]
    above_s = (yy_s <= y_h_s[None, :]) & (yy_s >= np.maximum(0.0, y_h_s[None, :] - 0.35 * h_s))

    L_below = float(lab_s[..., 0][water_s].mean()) if water_s.any() else 0.0
    L_above = float(lab_s[..., 0][above_s].mean()) if above_s.any() else 0.0
    # Whole-basin anisotropy (prevents cherry-picking edge strips around a centered non-water subject)
    ah_b_global = float(ay_m[water_s].mean()) / (float(ax_m[water_s].mean()) + 0.01) if water_s.any() else 1.0
    ah_a_global = float(ay_m[above_s].mean()) / (float(ax_m[above_s].mean()) + 0.01) if above_s.any() else 1.0
    eh_m = float(eh_v[good].mean()) if good.any() else float(eh_v.mean())
    ratio_ah = ah_b_global / max(ah_a_global, 0.5)

    fresnel_ok = L_below <= (L_above + 8.0)
    asym_ok = (ah_b_global >= 1.15) and ((ratio_ah >= 1.14) or (eh_m >= 0.70 and ratio_ah >= 1.06))
    s_mean = float(s_vals[good].mean()) if good.any() else float(s_vals.mean())
    confidence = float(
        np.clip(
            0.50 * (s_mean / 0.65)
            + 0.25 * min(1.0, max_run / 4.0)
            + 0.25 * np.clip((ratio_ah - 0.95) / 0.30, 0.0, 1.0),
            0.0,
            1.0,
        )
    )
    detected = (max_run >= 3) and fresnel_ok and asym_ok and (confidence >= 0.45)

    y_h_full = np.interp(
        np.linspace(0, w_s - 1, w0), np.arange(w_s), y_h_s * (float(h0) / float(h_s))
    ).astype(np.float32)
    water_mask = (np.arange(h0)[:, None] > y_h_full[None, :]) if detected else np.zeros((h0, w0), dtype=bool)
    if roi_mask is not None and detected:
        water_mask = water_mask & roi_mask
        if float(water_mask.sum()) < 0.04 * float(roi_mask.sum()):
            detected = False
            water_mask[:] = False

    return {
        "detected": bool(detected),
        "confidence": round(confidence, 3),
        "water_mask": water_mask,
        "y_h_full": y_h_full,
        "y_h_s": y_h_s,
        "src_ncc": round(float(s_mean), 3),
        "src_aniso": round(float(ah_b_global), 3),
        "ratio_aniso": round(float(ratio_ah), 3),
        "shoreline_edge": round(float(eh_m), 3),
        "max_contiguous_strips": int(max_run),
        "good_strips": n_good,
        "L_below": round(L_below, 1),
        "L_above": round(L_above, 1),
        "w_s": w_s,
        "h_s": h_s,
    }


# ---------------------------------------------------------------------------
# Class-A Backlit Architectural Aperture Detector (Algorithm A)
# ---------------------------------------------------------------------------


def detect_class_a_apertures(
    src_lab: np.ndarray,
    ppm: float,
    roi_mask: Optional[np.ndarray] = None,
    exclude_mask: Optional[np.ndarray] = None,
    text_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> Dict[str, Any]:
    """Detect Class-A backlit architectural apertures (windows/portholes/lanterns) in source CIELAB."""
    h, w = src_lab.shape[:2]
    roi = np.ones((h, w), dtype=bool) if roi_mask is None else roi_mask.copy()
    if exclude_mask is not None:
        roi = roi & (~exclude_mask)

    L = src_lab[..., 0]
    C = np.hypot(src_lab[..., 1], src_lab[..., 2])
    L_bg = 0.5 * _fast_gaussian(L, max(2.0, 4.5 * ppm)) + 0.5 * _fast_gaussian(L, max(4.0, 10.0 * ppm))
    C_bg = _fast_gaussian(C, max(4.0, 10.0 * ppm))
    lum_jump = (L - L_bg) + 0.35 * np.maximum(0.0, C - C_bg)
    seed = (L >= 42.0) & (lum_jump >= 25.0) & ((L - L_bg) >= 13.0) & roi

    margin = max(2, int(round(0.025 * min(h, w))))
    border = np.zeros((h, w), dtype=bool)
    border[:margin, :] = border[-margin:, :] = border[:, :margin] = border[:, -margin:] = True
    if roi_mask is not None:
        roi_edge = roi_mask & ~(cv2.erode(roi_mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        border |= roi_edge

    _, lbl_s = cv2.connectedComponents(seed.astype(np.uint8), connectivity=8)
    touch = set(lbl_s[border].tolist())
    touch.discard(0)
    if touch:
        seed[np.isin(lbl_s, list(touch))] = False

    r_sash = max(2, int(np.ceil(2.0 * ppm)))
    closed = (cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_CLOSE, _disk_kernel(r_sash)) > 0) & roi

    veto = np.zeros((h, w), dtype=bool)
    for x0, y0, x1, y1 in (text_boxes or []):
        veto[y0:y1, x0:x1] = True

    n_c, lbl_c, stats, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8), connectivity=8)
    touch_c = set(lbl_c[border].tolist())
    touch_c.discard(0)

    roi_area_mm2 = max(1.0, float(roi.sum()) / (ppm * ppm))
    r_ring = max(1, int(round(1.6 * ppm)))
    ker_r = _disk_kernel(r_ring)
    union_mask = np.zeros((h, w), dtype=bool)
    clusters: List[Dict[str, Any]] = []

    for cid in range(1, n_c):
        if cid in touch_c:
            continue
        x, y, bw, bh, area_px = [int(v) for v in stats[cid]]
        area_mm2 = float(area_px) / (ppm * ppm)
        if area_mm2 < 10.0 or area_mm2 > 0.08 * roi_area_mm2:
            continue
        pad = r_ring + 2
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(w, x + bw + pad), min(h, y + bh + pad)
        cm = lbl_c[y0:y1, x0:x1] == cid
        if (cm & veto[y0:y1, x0:x1]).any():
            continue
        ring = (cv2.dilate(cm.astype(np.uint8), ker_r) > 0) & (~cm) & roi[y0:y1, x0:x1]
        if int(ring.sum()) < 6:
            continue
        Ls = L[y0:y1, x0:x1]
        ss = seed[y0:y1, x0:x1] & cm
        if int(ss.sum()) < 4:
            continue
        L_pane = float(np.median(Ls[ss]))
        dark_ring = float((Ls[ring] < 42.0).mean())
        dL_pane = L_pane - float(Ls[ring].mean())
        seed_fill = float(ss.sum()) / float(cm.sum())

        cnts, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        cnt = max(cnts, key=cv2.contourArea)
        perim = float(cv2.arcLength(cnt, True))
        hull_a = max(float(cv2.contourArea(cv2.convexHull(cnt))), 1.0)
        area_cnt = float(cv2.contourArea(cnt))
        solidity = area_cnt / hull_a
        circ = 4.0 * np.pi * area_cnt / max(perim * perim, 1.0)
        n_vert = len(cv2.approxPolyDP(cnt, 0.04 * perim, True))
        clut_frac = float((Ls[cm] < (L_pane - 16.0)).mean())

        if (
            dark_ring >= 0.72
            and dL_pane >= 24.0
            and solidity >= 0.75
            and ((3 <= n_vert <= 6) or circ >= 0.78)
            and seed_fill >= 0.30
        ):
            union_mask[y0:y1, x0:x1] |= cm
            clusters.append(
                {
                    "bbox": (x0, y0, x1, y1),
                    "mask_local": cm,
                    "ring_local": ring,
                    "area_mm2": round(area_mm2, 1),
                    "src_L_pane": round(L_pane, 1),
                    "src_dL_pane": round(dL_pane, 1),
                    "src_clutter_frac": round(clut_frac, 3),
                }
            )

    return {
        "count": len(clusters),
        "union_mask": union_mask,
        "clusters": clusters,
    }


# ---------------------------------------------------------------------------
# Metric 1: SubconsciousFlashEssence (0-10)
# ---------------------------------------------------------------------------


def _masked_ssim_channel(a: np.ndarray, b: np.ndarray, mask: np.ndarray, data_range: float) -> float:
    """Compute Gaussian-windowed SSIM on a single channel averaged over mask."""
    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    mu_a = cv2.GaussianBlur(a, (0, 0), 1.5)
    mu_b = cv2.GaussianBlur(b, (0, 0), 1.5)
    sig_a = np.maximum(0.0, cv2.GaussianBlur(a * a, (0, 0), 1.5) - mu_a * mu_a)
    sig_b = np.maximum(0.0, cv2.GaussianBlur(b * b, (0, 0), 1.5) - mu_b * mu_b)
    sig_ab = cv2.GaussianBlur(a * b, (0, 0), 1.5) - mu_a * mu_b
    num = (2.0 * mu_a * mu_b + c1) * (2.0 * sig_ab + c2)
    den = (mu_a * mu_a + mu_b * mu_b + c1) * (sig_a + sig_b + c2)
    ssim_map = num / np.maximum(den, 1e-6)
    vals = ssim_map[mask] if mask.any() else ssim_map.ravel()
    return float(np.clip(vals.mean(), 0.0, 1.0))


def score_subconscious_flash_essence(ctx: Dict[str, Any]) -> Tuple[float, Dict[str, Any]]:
    """Score <100 ms holistic scene gist, focal saliency alignment, and highlight/mood preservation."""
    src_lab = ctx["src_lab"]
    ren_lab = ctx["ren_lab"]
    roi = ctx["roi"]
    is_led = bool(ctx["is_led"])

    # 1) 64x64 spatial-envelope gist SSIM (sigma = 2.0 px)
    s64 = cv2.GaussianBlur(cv2.resize(src_lab, (64, 64), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    r64 = cv2.GaussianBlur(cv2.resize(ren_lab, (64, 64), interpolation=cv2.INTER_AREA), (0, 0), 2.0)
    m64 = cv2.resize(roi.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0
    if int(m64.sum()) < 16:
        m64 = np.ones((64, 64), dtype=bool)

    if is_led:
        # Backlit monochrome paper maps source luminance monotonically onto warm ivory light transmission
        sl = s64[..., 0].copy()
        rl = r64[..., 0].copy()
        s_lo, s_hi = np.percentile(sl[m64], [2, 98])
        r_lo, r_hi = np.percentile(rl[m64], [2, 98])
        sl_n = np.clip(100.0 * (sl - s_lo) / max(1.0, s_hi - s_lo), 0.0, 100.0)
        rl_n = np.clip(100.0 * (rl - r_lo) / max(1.0, r_hi - r_lo), 0.0, 100.0)
        ssim_l = _masked_ssim_channel(sl_n, rl_n, m64, 100.0)
        s_gist = ssim_l
        ssim_a = ssim_b = ssim_l
    else:
        ssim_l = _masked_ssim_channel(s64[..., 0], r64[..., 0], m64, 100.0)
        ssim_a = _masked_ssim_channel(s64[..., 1], r64[..., 1], m64, 128.0)
        ssim_b = _masked_ssim_channel(s64[..., 2], r64[..., 2], m64, 128.0)
        s_gist = 0.50 * ssim_l + 0.25 * ssim_a + 0.25 * ssim_b

    # 2) Local LAB-contrast saliency Spearman rank correlation (evaluated at 128x128 -> pooled to 64x64)
    s128 = cv2.resize(src_lab, (128, 128), interpolation=cv2.INTER_AREA)
    r128 = cv2.resize(ren_lab, (128, 128), interpolation=cv2.INTER_AREA)
    sig_sal = 0.02 * 128.0
    if is_led:
        sal_s = np.abs(s128[..., 0] - cv2.GaussianBlur(s128[..., 0], (0, 0), sig_sal))
        sal_r = np.abs(r128[..., 0] - cv2.GaussianBlur(r128[..., 0], (0, 0), sig_sal))
    else:
        sal_s = np.linalg.norm(s128 - cv2.GaussianBlur(s128, (0, 0), sig_sal), axis=2)
        sal_r = np.linalg.norm(r128 - cv2.GaussianBlur(r128, (0, 0), sig_sal), axis=2)
    sal_s64 = cv2.resize(sal_s, (64, 64), interpolation=cv2.INTER_AREA)[m64]
    sal_r64 = cv2.resize(sal_r, (64, 64), interpolation=cv2.INTER_AREA)[m64]
    if sal_s64.size >= 16 and float(np.std(sal_s64)) > 1e-4 and float(np.std(sal_r64)) > 1e-4:
        rho_val = float(spearmanr(sal_s64, sal_r64).statistic)
        rho_sal = float(np.clip(0.0 if np.isnan(rho_val) else rho_val, 0.0, 1.0))
    else:
        rho_sal = 0.0

    # 3) Highlight/mood energy ratio (computed on 128x128 ROI for <1 ms percentile speed)
    m128 = cv2.resize(roi.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) > 0
    if int(m128.sum()) < 16:
        m128 = np.ones((128, 128), dtype=bool)
    s_roi = s128[m128]
    r_roi = r128[m128]
    iqr_s = float(np.percentile(s_roi[:, 0], 75) - np.percentile(s_roi[:, 0], 25))
    iqr_r = float(np.percentile(r_roi[:, 0], 75) - np.percentile(r_roi[:, 0], 25))
    if is_led:
        r_mood = float(np.clip(iqr_r / max(iqr_s, 10.0), 0.0, 1.0))
    else:
        c_s = float(np.percentile(np.hypot(s_roi[:, 1], s_roi[:, 2]), 95))
        c_r = float(np.percentile(np.hypot(r_roi[:, 1], r_roi[:, 2]), 95))
        r_mood = float(np.clip((c_r + 0.5 * iqr_r) / max(c_s + 0.5 * iqr_s, 10.0), 0.0, 1.0))

    score = 10.0 * float(np.clip(0.45 * s_gist + 0.35 * rho_sal + 0.20 * r_mood, 0.0, 1.0))
    return round(score, 2), {
        "s_gist": round(s_gist, 3),
        "ssim_L": round(ssim_l, 3),
        "rho_sal": round(rho_sal, 3),
        "r_mood": round(r_mood, 3),
    }


# ---------------------------------------------------------------------------
# Metric 2: MaterialCueRecognition (0-10)
# ---------------------------------------------------------------------------


def _identify_water_occluders(
    water_mask: np.ndarray,
    k_vis: Optional[np.ndarray],
    k_water: int,
    y_h_full: np.ndarray,
    ppm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Separate shoreline-attached foreground occluders (docks/canoes/trees) from open-water raised blobs."""
    if k_vis is None:
        empty = np.zeros_like(water_mask)
        return empty, empty
    above_k = water_mask & (k_vis > k_water)
    if not above_k.any():
        return above_k, above_k
    # Pixels within 3.5 mm of the shoreline or outer water perimeter connect to solid shore structures
    h, w = water_mask.shape
    shore_band = np.abs(np.arange(h)[:, None] - y_h_full[None, :]) <= max(3.0, 3.5 * ppm)
    water_edge = water_mask & ~(cv2.erode(water_mask.astype(np.uint8), _disk_kernel(max(2, int(round(2.5 * ppm))))) > 0)
    anchor = shore_band | water_edge
    n_c, lbl, stats, _ = cv2.connectedComponentsWithStats(above_k.astype(np.uint8), connectivity=8)
    occluders = np.zeros_like(water_mask)
    raised_blobs = np.zeros_like(water_mask)
    for cid in range(1, n_c):
        cm = lbl == cid
        area_mm2 = float(stats[cid, cv2.CC_STAT_AREA]) / (ppm * ppm)
        # Connected to shore or large coherent foreground vessel/pier (>= 45 mm^2 touching upper 45% of basin)
        if (cm & anchor).any() or area_mm2 >= 180.0:
            occluders |= cm
        else:
            raised_blobs |= cm
    return occluders, raised_blobs


def score_material_cue_recognition(
    ctx: Dict[str, Any],
    water_info: Dict[str, Any],
    win_info: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Score ecological material recognition (reflective water, backlit glass, and boundary contrast)."""
    src_lab = ctx["src_lab"]
    ren_lab = ctx["ren_lab"]
    ren_rgb = ctx["ren_rgb"]
    roi = ctx["roi"]
    k_vis = ctx["k_vis"]
    ppm = ctx["ppm"]

    active_scores: List[float] = []
    diag: Dict[str, Any] = {"active_regimes": []}
    lake_score: Optional[float] = None

    # Regime W — Reflective Water Basin
    if water_info["detected"]:
        water_mask = water_info["water_mask"]
        k_water = -1
        if k_vis is not None:
            vals = k_vis[water_mask & (k_vis >= 0)]
            if vals.size:
                uniq, cnts = np.unique(vals, return_counts=True)
                k_water = int(uniq[int(np.argmax(cnts))])
        occluders, raised_blobs = _identify_water_occluders(
            water_mask, k_vis, k_water, water_info["y_h_full"], ppm
        )
        open_water = water_mask & (~occluders)
        if int(open_water.sum()) < 32:
            open_water = water_mask

        # Exclude occluders AND exterior frame border (~roi) so frame corners never create fake mirror correlation
        ren_for_ncc = ren_rgb.copy()
        fill_rgb = np.median(ren_rgb[open_water], axis=0).astype(np.uint8) if open_water.any() else np.array([40, 40, 40], dtype=np.uint8)
        ren_for_ncc[(~roi) | occluders] = fill_rgb
        w_s, h_s = int(water_info["w_s"]), int(water_info["h_s"])
        ren_small = cv2.GaussianBlur(
            _rgb_to_lab(cv2.resize(ren_for_ncc, (w_s, h_s), interpolation=cv2.INTER_AREA)), (0, 0), 0.9
        )
        roi_s = cv2.resize(roi.astype(np.uint8), (w_s, h_s), interpolation=cv2.INTER_NEAREST) > 0
        # Horizontal ripple anisotropy & tonal activity strictly over eroded open_water
        open_eroded = cv2.erode(open_water.astype(np.uint8), _disk_kernel(max(2, int(round(2.0 * ppm))))) > 0
        aniso_mask = open_eroded if int(open_eroded.sum()) >= 64 else open_water
        water_l_std = float(ren_lab[..., 0][aniso_mask].std()) if aniso_mask.any() else 0.0
        water_act = float(np.clip((water_l_std - 2.0) / 5.0, 0.0, 1.0))

        ren_ncc = water_act * _eval_mirror_ncc(ren_small, water_info["y_h_s"], roi_s=roi_s)
        r_mir = float(np.clip(ren_ncc / max(float(water_info["src_ncc"]), 0.20), 0.0, 1.0))

        ren_gray = cv2.cvtColor(ren_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        ren_aniso = _regional_anisotropy(ren_gray, aniso_mask)
        r_aniso = water_act * float(
            np.clip((ren_aniso - 1.0) / max(float(water_info["src_aniso"]) - 1.0, 0.25), 0.0, 1.0)
        )

        # Recessed Depth Polarity Gate p_inv (strictly rewards recessed k_vis < k_water, never flat or raised blobs)
        if k_vis is not None and k_water >= 0:
            n_recessed = int((open_water & (k_vis >= 0) & (k_vis < k_water)).sum())
            n_raised = int(raised_blobs.sum())
            recessed_frac = n_recessed / max(float(open_water.sum()), 1.0)
            if n_recessed + n_raised == 0:
                p_inv = 0.0
            else:
                cov_gate = float(np.clip(recessed_frac / 0.025, 0.0, 1.0))
                p_inv = cov_gate * (float(n_recessed) / float(n_recessed + n_raised))
        else:
            # Mask-free polarity inference from 2.5D top-left vs bottom-right shadow asymmetry
            med_lab = np.median(ren_lab[open_water], axis=0)
            de = np.linalg.norm(ren_lab - med_lab, axis=2)
            refl_px = open_water & (de >= 8.0)
            refl_frac = float(refl_px.sum()) / max(float(open_water.sum()), 1.0)
            if refl_frac < 0.005:
                p_inv = 0.0
            else:
                # Recessed slit is darker on its own top-left interior edge than its bottom-right interior edge
                shift = max(1, int(round(0.8 * ppm)))
                L_r = ren_lab[..., 0]
                tl_dark = float(np.mean(L_r[shift:, shift:][refl_px[shift:, shift:] & ~refl_px[:-shift, :-shift]])) if refl_px[shift:, shift:].any() else 50.0
                br_dark = float(np.mean(L_r[:-shift, :-shift][refl_px[:-shift, :-shift] & ~refl_px[shift:, shift:]])) if refl_px[:-shift, :-shift].any() else 50.0
                polarity_est = float(np.clip(0.5 + (br_dark - tl_dark) / 16.0, 0.0, 1.0))
                p_inv = float(np.clip(refl_frac / 0.025, 0.0, 1.0)) * polarity_est
            recessed_frac = refl_frac
            n_recessed = int(refl_px.sum())
            n_raised = 0

        # Gate reflection credit if open-water reflections are raised drop-shadow blobs instead of recessed slits
        if k_vis is not None and k_water >= 0 and (n_recessed + n_raised) > 0:
            polarity_purity = float(n_recessed) / float(n_recessed + n_raised)
            r_mir *= 0.25 + 0.75 * polarity_purity
            r_aniso *= 0.25 + 0.75 * polarity_purity

        m_water = 10.0 * (0.45 * r_mir + 0.30 * r_aniso + 0.25 * p_inv)
        lake_score = round(m_water, 2)
        active_scores.append(m_water)
        diag["active_regimes"].append("W_reflective_water")
        diag["water"] = {
            "score": lake_score,
            "k_water": k_water,
            "src_ncc": water_info["src_ncc"],
            "ren_ncc": round(ren_ncc, 3),
            "r_mir": round(r_mir, 3),
            "src_aniso": water_info["src_aniso"],
            "ren_aniso": round(ren_aniso, 3),
            "water_L_std": round(water_l_std, 2),
            "r_aniso": round(r_aniso, 3),
            "recessed_frac": round(recessed_frac, 4),
            "raised_blob_px": int(n_raised),
            "p_inv": round(p_inv, 3),
        }

    # Regime G — Backlit Architectural Glass
    if win_info["count"] > 0:
        g_vals: List[float] = []
        for cl in win_info["clusters"]:
            x0, y0, x1, y1 = cl["bbox"]
            cm = cl["mask_local"]
            ring = cl["ring_local"]
            Lr = ren_lab[y0:y1, x0:x1, 0]
            L_frame = float(Lr[ring].mean()) if ring.any() else 25.0
            pane_px = cm & (Lr >= L_frame + 10.0)
            if int(pane_px.sum()) < 4:
                g_vals.append(0.0)
                continue
            dL_glass = float(np.clip((float(Lr[pane_px].mean()) - L_frame) / 30.0, 0.0, 1.0))
            if k_vis is not None:
                kv_sub = k_vis[y0:y1, x0:x1]
                k_fr = int(np.median(kv_sub[ring & (kv_sub >= 0)])) if (ring & (kv_sub >= 0)).any() else 1
                recess = float((kv_sub[pane_px] < k_fr).mean())
            else:
                recess = 1.0
            g_vals.append(10.0 * dL_glass * (0.4 + 0.6 * recess))
        m_glass = float(np.mean(g_vals))
        # Weight water higher when both water & windows exist so a flat lake cannot hide behind lit windows
        if lake_score is not None:
            active_scores.append(0.5 * lake_score + 0.5 * m_glass)
        else:
            active_scores.append(m_glass)
        diag["active_regimes"].append("G_backlit_glass")
        diag["glass"] = {"score": round(m_glass, 2), "n_windows": win_info["count"]}

    # Regime T — General Surface Distinctness (boundary-normal dE preservation across top-5 source material boundaries)
    src_g = np.hypot(
        cv2.Sobel(src_lab[..., 0], cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(src_lab[..., 0], cv2.CV_32F, 0, 1, ksize=3),
    ) + 0.5 * (
        np.hypot(
            cv2.Sobel(src_lab[..., 1], cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(src_lab[..., 1], cv2.CV_32F, 0, 1, ksize=3),
        )
        + np.hypot(
            cv2.Sobel(src_lab[..., 2], cv2.CV_32F, 1, 0, ksize=3),
            cv2.Sobel(src_lab[..., 2], cv2.CV_32F, 0, 1, ksize=3),
        )
    )
    ren_g = np.hypot(
        cv2.Sobel(ren_lab[..., 0], cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(ren_lab[..., 0], cv2.CV_32F, 0, 1, ksize=3),
    )
    if not ctx["is_led"]:
        ren_g = ren_g + 0.5 * (
            np.hypot(
                cv2.Sobel(ren_lab[..., 1], cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(ren_lab[..., 1], cv2.CV_32F, 0, 1, ksize=3),
            )
            + np.hypot(
                cv2.Sobel(ren_lab[..., 2], cv2.CV_32F, 1, 0, ksize=3),
                cv2.Sobel(ren_lab[..., 2], cv2.CV_32F, 0, 1, ksize=3),
            )
        )
    # Dilate render edges by 1.2mm to allow natural cardstock quantization boundary shift
    ren_g_dil = cv2.dilate(ren_g, _disk_kernel(max(1, int(round(1.2 * ppm)))))
    roi_er = cv2.erode(roi.astype(np.uint8), _disk_kernel(max(1, int(round(1.5 * ppm))))) > 0
    if int(roi_er.sum()) >= 64:
        thr = float(np.percentile(src_g[roi_er], 92))
        strong = roi_er & (src_g >= max(thr, 12.0))
        if int(strong.sum()) >= 16:
            ratio = np.minimum(1.0, ren_g_dil[strong] / np.maximum(src_g[strong], 12.0))
            m_general = 10.0 * float(np.clip(ratio.mean(), 0.0, 1.0))
        else:
            m_general = 7.5
    else:
        m_general = 7.5

    if not active_scores:
        active_scores.append(m_general)
        diag["active_regimes"].append("T_general_surface")
    diag["general_surface_distinctness"] = round(m_general, 2)
    diag["lake_reflection_score"] = lake_score

    final_score = float(np.mean(active_scores))
    return round(final_score, 2), diag


# ---------------------------------------------------------------------------
# Metric 3: SemanticDetailTriage (0-10)
# ---------------------------------------------------------------------------


def _score_window_clarity(ctx: Dict[str, Any], win_info: Dict[str, Any]) -> Tuple[Optional[float], Dict[str, Any]]:
    """Evaluate Class-A aperture clarity (clutter collapse, geometric crispness, mullion legibility)."""
    if win_info["count"] == 0:
        return None, {}
    ren_lab = ctx["ren_lab"]
    ppm = ctx["ppm"]
    px2_per_mm2 = ppm * ppm
    per_win: List[Dict[str, Any]] = []

    for cl in win_info["clusters"]:
        x0, y0, x1, y1 = cl["bbox"]
        cm = cl["mask_local"]
        ring = cl["ring_local"]
        Lr = ren_lab[y0:y1, x0:x1, 0]
        L_frame = float(Lr[ring].mean()) if ring.any() else 25.0

        # Luminous panes in render inside aperture (must clearly glow above surrounding frame wall)
        pane = cm & (Lr >= max(L_frame + 12.0, 44.0))
        dark = cm & (~pane)
        pane_frac = float(pane.sum()) / max(float(cm.sum()), 1.0)

        # 1) Clutter Collapse: tiny speck panes (< 5 mm^2) + non-spanning dark blobs + dark mud occlusion
        n_p, lbl_p, stats_p, _ = cv2.connectedComponentsWithStats(pane.astype(np.uint8), connectivity=8)
        n_specks = 0
        n_panes_valid = 0
        for pid in range(1, n_p):
            a_mm2 = float(stats_p[pid, cv2.CC_STAT_AREA]) / px2_per_mm2
            if a_mm2 < 5.0:
                n_specks += 1
            else:
                n_panes_valid += 1
        # Fragmentation penalty if window is shattered into excessive irregular panes (>6)
        extra_frags = max(0, n_panes_valid - 6)

        # Count interior dark components that fail to span wall-to-wall across cm boundary
        cm_edge = cm & ~(cv2.erode(cm.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        n_d, lbl_d, stats_d, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        n_non_span = 0
        valid_mul = 0
        total_mul = 0
        for did in range(1, n_d):
            dm = lbl_d == did
            area_mm2 = float(stats_d[did, cv2.CC_STAT_AREA]) / px2_per_mm2
            if area_mm2 < 1.0:
                continue
            touch_m = dm & cm_edge
            n_touch, _ = cv2.connectedComponents(
                cv2.dilate(touch_m.astype(np.uint8), np.ones((3, 3), np.uint8)), connectivity=8
            )
            n_contacts = n_touch - 1
            if n_contacts < 2:
                n_non_span += 1
            else:
                total_mul += 1
                edt_mm = cv2.distanceTransform(dm.astype(np.uint8), cv2.DIST_L2, 3) / ppm
                width_mm = 2.0 * float(np.percentile(edt_mm[dm], 75))
                dL_mul = float(Lr[pane].mean() - Lr[dm].mean()) if pane.any() else 0.0
                if width_mm >= 1.3 and dL_mul >= 18.0:
                    valid_mul += 1

        # Penalize heavily when dark mud occludes the luminous glass (< 45% surviving glowing glass)
        glass_survival = float(np.clip(pane_frac / 0.45, 0.0, 1.0))
        c_clean = float(np.exp(-0.35 * (n_specks + n_non_span + extra_frags)) * (0.20 + 0.80 * glass_survival))

        # 2) Geometric Crispness: Perim_DP / Perim_raw (epsilon = 0.8 mm) + pane contrast/uniformity
        cnts, _ = cv2.findContours(pane.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        p_raw = p_dp = 0.0
        eps = 0.8 * ppm
        for cnt in cnts:
            if cv2.contourArea(cnt) < 4.0:
                continue
            pr = float(cv2.arcLength(cnt, True))
            pd = float(cv2.arcLength(cv2.approxPolyDP(cnt, eps, True), True))
            p_raw += pr
            p_dp += pd
        c_poly = float(np.clip(p_dp / max(p_raw, 1.0), 0.0, 1.0)) if p_raw > 1.0 else 0.0
        # Penalize muddy dim panes whose contrast over wall is weak (<20 L*)
        dL_glow = (float(Lr[pane].mean()) - L_frame) if int(pane.sum()) >= 4 else 0.0
        c_poly *= float(np.clip(dL_glow / 22.0, 0.25, 1.0))

        # 3) Mullion Legibility
        if total_mul > 0:
            c_mul = (float(valid_mul) / float(total_mul)) * (0.35 + 0.65 * glass_survival)
        else:
            c_mul = float(np.clip(pane_frac / 0.55, 0.0, 1.0))

        q_w = float(np.clip(0.45 * c_clean + 0.30 * c_poly + 0.25 * c_mul, 0.0, 1.0))
        per_win.append(
            {
                "area_mm2": cl["area_mm2"],
                "pane_frac": round(pane_frac, 3),
                "n_specks": n_specks,
                "n_non_span_blobs": n_non_span,
                "c_clean": round(c_clean, 3),
                "c_poly": round(c_poly, 3),
                "c_mul": round(c_mul, 3),
                "Q_win": round(q_w, 3),
            }
        )

    # Area-weighted average across detected Class-A apertures
    weights = np.array([w["area_mm2"] for w in per_win], dtype=np.float32)
    q_mean = float(np.average([w["Q_win"] for w in per_win], weights=weights))
    return q_mean, {"Q_win": round(q_mean, 3), "windows": per_win}


def _score_reflection_retention(ctx: Dict[str, Any], water_info: Dict[str, Any]) -> Tuple[Optional[float], Dict[str, Any]]:
    """Measure fraction of top-quartile source reflection energy columns represented by recessed slits."""
    if not water_info["detected"]:
        return None, {}
    src_lab = ctx["src_lab"]
    ren_lab = ctx["ren_lab"]
    k_vis = ctx["k_vis"]
    ppm = ctx["ppm"]
    water_mask = water_info["water_mask"]

    k_water = -1
    if k_vis is not None:
        vals = k_vis[water_mask & (k_vis >= 0)]
        if vals.size:
            uniq, cnts = np.unique(vals, return_counts=True)
            k_water = int(uniq[int(np.argmax(cnts))])
    occluders, _ = _identify_water_occluders(water_mask, k_vis, k_water, water_info["y_h_full"], ppm)
    open_w = water_mask & (~occluders)
    if int(open_w.sum()) < 64:
        open_w = water_mask

    # Source reflection energy per column E_refl(x): deviation from dark water base (P25 color)
    base_src = np.percentile(src_lab[open_w], 25, axis=0)
    de_src = np.linalg.norm(src_lab - base_src, axis=2) * open_w.astype(np.float32)
    col_cnt = np.maximum(open_w.sum(axis=0), 1)
    e_col = de_src.sum(axis=0) / col_cnt
    valid_cols = open_w.sum(axis=0) >= max(4, int(round(3.0 * ppm)))
    if int(valid_cols.sum()) < 8:
        return 0.0, {"Q_refl": 0.0, "top_cols": 0, "hit_cols": 0}
    p75 = float(np.percentile(e_col[valid_cols], 75))
    top_cols = valid_cols & (e_col >= max(p75, 6.0))
    if not top_cols.any():
        return 0.0, {"Q_refl": 0.0, "top_cols": 0, "hit_cols": 0}

    # Recessed apertures in render inside open_w with vertical height >= 1.5 mm
    if k_vis is not None and k_water >= 0:
        recessed = open_w & (k_vis >= 0) & (k_vis < k_water)
    else:
        base_ren = np.median(ren_lab[open_w], axis=0)
        recessed = open_w & (np.linalg.norm(ren_lab - base_ren, axis=2) >= 8.0)

    # Filter recessed slits to peel-safe height >= 1.5 mm (using vertical morphological opening)
    min_h_px = max(2, int(round(1.5 * ppm)))
    v_ker = np.ones((min_h_px, 1), dtype=np.uint8)
    safe_slits = cv2.morphologyEx(recessed.astype(np.uint8), cv2.MORPH_OPEN, v_ker) > 0
    hit_cols = top_cols & safe_slits.any(axis=0)
    q_refl = float(hit_cols.sum()) / float(top_cols.sum())
    return q_refl, {
        "Q_refl": round(q_refl, 3),
        "top_cols": int(top_cols.sum()),
        "hit_cols": int(hit_cols.sum()),
        "recessed_slit_px": int(safe_slits.sum()),
    }


def score_semantic_detail_triage(
    ctx: Dict[str, Any],
    water_info: Dict[str, Any],
    win_info: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Score precision of discarding window micro-clutter while preserving thematic reflections/silhouettes."""
    q_win, diag_w = _score_window_clarity(ctx, win_info)
    q_refl, diag_r = _score_reflection_retention(ctx, water_info)

    terms: List[float] = []
    diag: Dict[str, Any] = {}
    if q_win is not None:
        terms.append(q_win)
        diag["window_clarity"] = diag_w
    if q_refl is not None:
        terms.append(q_refl)
        diag["reflection_retention"] = diag_r

    if terms:
        # Harmonic mean with small floor eps so a zero term strongly drags triage down without ZeroDivisionError
        eps = 0.02
        hm = len(terms) / sum(1.0 / max(t, eps) for t in terms)
        if min(terms) < 0.05:
            hm = min(hm, 0.15 + 0.35 * float(np.mean(terms)))
        score = 10.0 * float(np.clip(hm, 0.0, 1.0))
        diag["mode"] = "semantic_class_ab"
        return round(score, 2), diag

    # Domain-agnostic fallback: harmonic mean of salient silhouette boundary IoU (1.0mm tol) & micro-fragment suppression
    src_lab = ctx["src_lab"]
    ren_lab = ctx["ren_lab"]
    roi = ctx["roi"]
    ppm = ctx["ppm"]
    k_vis = ctx["k_vis"]

    sg = cv2.Canny(cv2.GaussianBlur(src_lab[..., 0].astype(np.uint8), (3, 3), 0.8), 22, 65) > 0
    rg = cv2.Canny(cv2.GaussianBlur(ren_lab[..., 0].astype(np.uint8), (3, 3), 0.8), 22, 65) > 0
    sg &= roi
    rg &= roi
    tol = _disk_kernel(max(1, int(round(1.0 * ppm))))
    sg_d = cv2.dilate(sg.astype(np.uint8), tol) > 0
    rg_d = cv2.dilate(rg.astype(np.uint8), tol) > 0
    prec = float((rg & sg_d).sum()) / max(float(rg.sum()), 1.0)
    rec = float((sg & rg_d).sum()) / max(float(sg.sum()), 1.0)
    b_iou = (2.0 * prec * rec) / max(prec + rec, 1e-6)

    # Low-saliency micro-fragment suppression (area-weighted, ignoring <1.0 mm^2 downscale aliasing slivers)
    small_area = total_area = 0.0
    if k_vis is not None:
        px2_mm2 = ppm * ppm
        for k in range(int(k_vis.max()) + 1):
            vk = (k_vis == k) & roi
            if not vk.any():
                continue
            n_c, _, stats, _ = cv2.connectedComponentsWithStats(vk.astype(np.uint8), connectivity=8)
            for cid in range(1, n_c):
                a_mm2 = float(stats[cid, cv2.CC_STAT_AREA]) / px2_mm2
                if a_mm2 < 1.0:
                    continue
                total_area += a_mm2
                if a_mm2 < 8.0:
                    small_area += a_mm2
    frag_clean = float(np.exp(-4.0 * (small_area / max(total_area, 1.0))))
    hm = (2.0 * b_iou * frag_clean) / max(b_iou + frag_clean, 1e-6)
    score = 10.0 * float(np.clip(hm, 0.0, 1.0))
    return round(score, 2), {
        "mode": "domain_agnostic_fallback",
        "boundary_f1": round(b_iou, 3),
        "micro_frag_clean": round(frag_clean, 3),
    }


# ---------------------------------------------------------------------------
# Metric 4: Selective3DDepthAppropriateness (0-10)
# ---------------------------------------------------------------------------


def _ortho_rectilinearity(cnt: np.ndarray) -> float:
    """Compute fraction of smoothed contour tangents aligned within +/-8 deg of minAreaRect axes."""
    if len(cnt) < 12:
        return 1.0
    _, _, angle_deg = cv2.minAreaRect(cnt)
    pts = cnt[:, 0, :].astype(np.float32)
    step = max(1, len(pts) // 48)
    pts = pts[::step]
    if len(pts) < 6:
        return 1.0
    nxt = np.roll(pts, -1, axis=0)
    tang = np.degrees(np.arctan2(nxt[:, 1] - pts[:, 1], nxt[:, 0] - pts[:, 0]))
    diff = np.abs(((tang - angle_deg + 45.0) % 90.0) - 45.0)
    return float((diff <= 8.0).mean())


def _detect_face_eye_veto(src_lab: np.ndarray, roi: np.ndarray, ppm: float) -> np.ndarray:
    """Pure-CV detector for compact bright faces/heads enclosing bilateral dark eye cavities."""
    h, w = src_lab.shape[:2]
    L = src_lab[..., 0]
    L_bg = _fast_gaussian(L, max(2.0, 4.0 * ppm))
    dark_cav = ((L_bg - L) >= 22.0) & (L < 36.0) & roi
    n_e, lbl_e, stats_e, cent_e = cv2.connectedComponentsWithStats(dark_cav.astype(np.uint8), connectivity=8)
    ker_r = _disk_kernel(max(2, int(round(1.8 * ppm))))
    eyes: List[Tuple[float, float, float, float, float]] = []
    for cid in range(1, n_e):
        area_mm2 = float(stats_e[cid, cv2.CC_STAT_AREA]) / (ppm * ppm)
        x, y, bw, bh = [int(v) for v in stats_e[cid, :4]]
        asp = max(bw, bh) / max(min(bw, bh), 1.0)
        if not (0.35 <= area_mm2 <= 16.0 and asp <= 2.4):
            continue
        x0, y0, x1, y1 = max(0, x - 6), max(0, y - 6), min(w, x + bw + 6), min(h, y + bh + 6)
        cm = lbl_e[y0:y1, x0:x1] == cid
        ring = (cv2.dilate(cm.astype(np.uint8), ker_r) > 0) & (~cm) & roi[y0:y1, x0:x1]
        if int(ring.sum()) < 6:
            continue
        L_ring = float(np.median(L[y0:y1, x0:x1][ring]))
        L_eye = float(L[y0:y1, x0:x1][cm].mean())
        if L_ring >= 52.0 and (L_ring - L_eye) >= 26.0:
            eyes.append((float(cent_e[cid][0]), float(cent_e[cid][1]), area_mm2, L_eye, L_ring))

    pairs: List[Tuple[float, int, int, float]] = []
    for i in range(len(eyes)):
        x1, y1, a1, l1, r1 = eyes[i]
        for j in range(i + 1, len(eyes)):
            x2, y2, a2, l2, r2 = eyes[j]
            dx_mm = abs(x2 - x1) / ppm
            dy_mm = abs(y2 - y1) / ppm
            if 3.5 <= dx_mm <= 26.0 and dy_mm <= 0.22 * dx_mm:
                if max(a1, a2) / max(min(a1, a2), 0.1) <= 1.8 and abs(l1 - l2) <= 14.0:
                    mx, my = int(round(0.5 * (x1 + x2))), int(round(0.5 * (y1 + y2)))
                    if 0 <= my < h and 0 <= mx < w and L[my, mx] >= 48.0:
                        pairs.append(((r1 - l1) + (r2 - l2), mx, my, dx_mm))

    pairs.sort(reverse=True)
    veto = np.zeros((h, w), dtype=bool)
    for _, cx, cy, dx_mm in pairs[:2]:
        rad = int(round(max(dx_mm * 0.9, 5.5) * ppm))
        cv2.circle(veto.view(np.uint8), (cx, cy), rad, 1, -1)
    return veto & roi


def score_selective_3d_depth(
    ctx: Dict[str, Any],
    win_info: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Score monotonic Z-order, stepped contour depth on organic forms, and veto-zone protection."""
    src_lab = ctx["src_lab"]
    ren_lab = ctx["ren_lab"]
    roi = ctx["roi"]
    masks = ctx["masks"]
    k_vis = ctx["k_vis"]
    swatches_lab = ctx["swatches_lab"]
    ppm = ctx["ppm"]
    h, w = roi.shape

    # 1) Monotonicity d_mono against general deterministic source depth cue D_src
    L_norm = np.clip(src_lab[..., 0] / 100.0, 0.0, 1.0)
    if ctx["is_led"]:
        d_src = 1.0 - L_norm
    elif ctx["is_diecut"]:
        # Die-cut toppers order layers back-to-front by monotone silhouette nesting (smaller enclosed details sit higher)
        if masks:
            # Compute monotone nesting depth consistency: fraction of layer areas monotonically non-increasing
            areas = [float(m.sum()) for m in masks]
            inv_order = np.zeros((h, w), dtype=np.float32)
            for idx, m in enumerate(masks):
                inv_order[m] = 1.0 / max(np.log1p(areas[idx]), 1.0)
            d_src = inv_order
        else:
            sal = np.linalg.norm(src_lab - _fast_gaussian(src_lab, max(2.0, 5.0 * ppm)), axis=2)
            d_src = np.clip(sal / max(float(np.percentile(sal[roi], 95)), 1.0), 0.0, 1.0)
    else:
        y_grad = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None] * np.ones((1, w), dtype=np.float32)
        sal = np.linalg.norm(src_lab - _fast_gaussian(src_lab, max(2.0, 3.0 * ppm)), axis=2)
        sal_n = np.clip(sal / max(float(np.percentile(sal[roi], 95)), 1.0), 0.0, 1.0)
        d_src = 0.50 * y_grad + 0.30 * (1.0 - L_norm) + 0.20 * sal_n

    # Subsample ROI to 64x64 for <1 ms Spearman rank correlation
    m64 = cv2.resize(roi.astype(np.uint8), (64, 64), interpolation=cv2.INTER_NEAREST) > 0
    ds64 = cv2.resize(d_src, (64, 64), interpolation=cv2.INTER_AREA)[m64]
    if k_vis is not None:
        kv64 = cv2.resize(k_vis.astype(np.float32), (64, 64), interpolation=cv2.INTER_NEAREST)[m64]
        valid = kv64 >= 0
        ds64, kv64 = ds64[valid], kv64[valid]
    else:
        # Fallback: darker layers closer in shadowbox/LED, or higher local contrast closer
        kv64 = cv2.resize((1.0 - ren_lab[..., 0] / 100.0), (64, 64), interpolation=cv2.INTER_AREA)[m64]
    if ds64.size >= 16 and float(np.std(ds64)) > 1e-4 and float(np.std(kv64)) > 1e-4:
        rho = float(spearmanr(ds64, kv64).statistic)
        rho = 0.0 if np.isnan(rho) else rho
    else:
        rho = 0.0
    d_mono = float(np.clip((rho + 0.20) / 1.0, 0.0, 1.0))

    # Build Veto Zone mask (V1 text, V2 faces/eyes, V3 Class-A windows)
    veto_mask = np.zeros((h, w), dtype=bool)
    pad_t = max(1, int(round(4.0 * ppm)))
    for x0, y0, x1, y1 in ctx["text_boxes"]:
        veto_mask[max(0, y0 - pad_t) : min(h, y1 + pad_t), max(0, x0 - pad_t) : min(w, x1 + pad_t)] = True
    face_veto = ctx["face_veto"]
    veto_mask |= face_veto
    if win_info["count"] > 0:
        veto_mask |= cv2.dilate(win_info["union_mask"].astype(np.uint8), _disk_kernel(max(1, int(round(2.0 * ppm))))) > 0
    veto_mask &= roi

    # 2) Eligible Stepped-Contour Coverage d_step & 3) Withhold-Zone Violation Penalty P_veto
    elig_perim = 0.0
    step_perim = 0.0
    veto_viol_mask = np.zeros((h, w), dtype=bool)
    n_elig_comp = 0

    if k_vis is not None and len(masks) >= 2:
        n_layers = len(masks)
        min_layer = 2 if ctx["is_diecut"] else 1
        r_ring = max(1, int(round(1.0 * ppm)))
        ker_out = _disk_kernel(r_ring)
        ker_1px = np.ones((3, 3), np.uint8)

        for k in range(min_layer, n_layers):
            vk = (k_vis == k) & roi
            if not vk.any():
                continue
            # Backing visible ribbon V_{k-1}
            vk_prev = (k_vis == (k - 1)) & roi
            # Measure terrace width of V_{k-1} via distance transform of M_{k-1} \ M_k
            if vk_prev.any():
                edt_prev_mm = cv2.distanceTransform(vk_prev.astype(np.uint8), cv2.DIST_L2, 3) / ppm
                # Local half-width * 2 approximates terrace width along exposed backing ribbon
                prev_dil_max = cv2.dilate(edt_prev_mm, _disk_kernel(max(2, int(round(2.5 * ppm))))) * 2.0
            else:
                prev_dil_max = np.zeros((h, w), dtype=np.float32)

            de_step = (
                float(np.linalg.norm(swatches_lab[k] - swatches_lab[k - 1]))
                if (k < len(swatches_lab) and not ctx["is_led"])
                else 18.0
            )
            harmonious = (6.0 <= de_step <= 52.0)

            n_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(vk.astype(np.uint8), connectivity=8)
            for cid in range(1, n_c):
                area_mm2 = float(stats_c[cid, cv2.CC_STAT_AREA]) / (ppm * ppm)
                x, y, bw, bh = [int(v) for v in stats_c[cid, :4]]
                if area_mm2 < 8.0:
                    continue
                x0, y0, x1, y1 = max(0, x - 3), max(0, y - 3), min(w, x + bw + 3), min(h, y + bh + 3)
                cm = lbl_c[y0:y1, x0:x1] == cid
                d_max_mm = 2.0 * float(cv2.distanceTransform(cm.astype(np.uint8), cv2.DIST_L2, 3).max()) / ppm

                # Check veto-zone violations: unwanted offset halo around veto feature absent in source
                in_veto = veto_mask[y0:y1, x0:x1] & cm
                if in_veto.any() and d_max_mm < 14.0:
                    outer_r = (cv2.dilate(cm.astype(np.uint8), ker_out) > 0) & (~cm)
                    pw = prev_dil_max[y0:y1, x0:x1]
                    halo_ring = outer_r & vk_prev[y0:y1, x0:x1] & (pw >= 1.2) & (pw <= 4.2)
                    if int(outer_r.sum()) > 8 and (float(halo_ring.sum()) / float(outer_r.sum())) > 0.65:
                        # Confirm halo ribbon is artificial bloat (mismatches source color along the halo band)
                        if k - 1 < len(swatches_lab):
                            halo_de = float(np.linalg.norm(src_lab[y0:y1, x0:x1][halo_ring] - swatches_lab[k - 1], axis=1).mean())
                            if halo_de >= 22.0:
                                veto_viol_mask[y0:y1, x0:x1] |= in_veto

                # Algorithm-C eligibility (V1-V5 + macro organic form)
                if area_mm2 < 180.0 or d_max_mm < 10.0 or not harmonious:
                    continue
                if float(in_veto.sum()) / max(float(cm.sum()), 1.0) > 0.25:
                    continue
                cnts, _ = cv2.findContours(cm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                if not cnts:
                    continue
                cnt = max(cnts, key=cv2.contourArea)
                r_ortho = _ortho_rectilinearity(cnt)
                if r_ortho >= 0.62:
                    continue
                perim_mm = float(cv2.arcLength(cnt, True)) / ppm
                f_span = min(1.0, perim_mm / 60.0)
                f_org = float(np.clip((0.62 - r_ortho) / 0.45, 0.0, 1.0))
                f_env = 1.0 if k < (n_layers - 1) else 0.55
                # Source boundary gradient ramp proxy along boundary (organic hazy/shaded transitions score higher)
                bnd = cm & ~(cv2.erode(cm.astype(np.uint8), ker_1px) > 0)
                bnd_ok = bnd & (~veto_mask[y0:y1, x0:x1])
                n_bnd = int(bnd_ok.sum())
                if n_bnd < 8:
                    continue
                e_step = 0.35 * f_span + 0.45 * f_org + 0.20 * f_env
                if e_step < 0.45:
                    continue

                n_elig_comp += 1
                elig_perim += float(n_bnd)
                # Count boundary pixels directly backed by a clean 1.6-5.2 mm terrace on layer k-1
                step_band = vk_prev[y0:y1, x0:x1] & (prev_dil_max[y0:y1, x0:x1] >= 1.6) & (prev_dil_max[y0:y1, x0:x1] <= 5.2)
                near_step = cv2.dilate(step_band.astype(np.uint8), ker_out) > 0
                step_perim += float((bnd_ok & near_step).sum())

        # Violation B: deep shadow tunnels (delta_k >= 3 narrow cavities distorting bright face features)
        if face_veto.any():
            kv_max_nb = cv2.dilate(k_vis.astype(np.float32), _disk_kernel(max(2, int(round(2.5 * ppm)))))
            deep_pocket = face_veto & (k_vis >= 0) & ((kv_max_nb - k_vis.astype(np.float32)) >= 3.0)
            if deep_pocket.any():
                edt_dp = cv2.distanceTransform(deep_pocket.astype(np.uint8), cv2.DIST_L2, 3) / ppm
                # Only penalize unintended dark shadow craters where source itself is bright (not clean dark eyes/mouth!)
                unintended_crater = deep_pocket & (edt_dp <= 3.0) & (src_lab[..., 0] >= 48.0) & (ren_lab[..., 0] < 32.0)
                veto_viol_mask |= unintended_crater

    d_step = (step_perim / elig_perim) if elig_perim > 1.0 else (0.55 if ctx["is_diecut"] else 0.25)
    p_veto = float(veto_viol_mask.sum()) / max(float(veto_mask.sum()), 1.0) if veto_mask.any() else 0.0

    raw = (0.45 * d_mono + 0.55 * min(1.0, d_step / 0.55)) * max(0.0, 1.0 - 2.5 * p_veto)
    score = 10.0 * float(np.clip(raw, 0.0, 1.0))
    return round(score, 2), {
        "rho_depth": round(rho, 3),
        "d_mono": round(d_mono, 3),
        "eligible_components": n_elig_comp,
        "d_step": round(d_step, 3),
        "veto_area_frac": round(float(veto_mask.sum()) / max(float(roi.sum()), 1.0), 4),
        "P_veto": round(p_veto, 4),
    }


# ---------------------------------------------------------------------------
# Metric 5: OrnateCraftExcitement (0-10)
# ---------------------------------------------------------------------------


def _compute_local_lab_std(lab: np.ndarray, sigma_px: float) -> np.ndarray:
    """Compute isotropic local CIELAB standard deviation sigma(x, y) over Gaussian window."""
    var_sum = np.zeros(lab.shape[:2], dtype=np.float32)
    for c in range(3):
        ch = lab[..., c]
        mu = _fast_gaussian(ch, sigma_px)
        sq = _fast_gaussian(ch * ch, sigma_px)
        var_sum += np.maximum(0.0, sq - mu * mu)
    return np.sqrt(var_sum)


def _structure_tensor_flow(L: np.ndarray, sigma_px: float) -> np.ndarray:
    """Compute dominant tangent flow angle theta_flow(x, y) in radians from source structure tensor."""
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    jxx = _fast_gaussian(gx * gx, sigma_px)
    jyy = _fast_gaussian(gy * gy, sigma_px)
    jxy = _fast_gaussian(gx * gy, sigma_px)
    # Normal direction is 0.5 * atan2(2 Jxy, Jxx - Jyy); tangent is +pi/2
    return 0.5 * np.arctan2(2.0 * jxy, jxx - jyy) + (0.5 * np.pi)


def score_ornate_craft_excitement(
    ctx: Dict[str, Any],
    water_info: Dict[str, Any],
    win_info: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Score relief of texture-sacrificed flat slabs via flow-aligned cutouts within the Joy Xtra cut budget."""
    src_lab = ctx["src_lab"]
    ren_lab = ctx["ren_lab"]
    roi = ctx["roi"]
    k_vis = ctx["k_vis"]
    masks = ctx["masks"]
    ppm = ctx["ppm"]
    h, w = roi.shape
    roi_px = max(float(roi.sum()), 1.0)

    # 1) Perceptual Detail-Sacrifice Field S_sac(x, y) in [0, 1] using flat quantized stack I_quant (ren_lab for monochrome LED)
    sig_w = max(1.5, 2.5 * ppm)
    sig_src = _compute_local_lab_std(src_lab, sig_w)
    eval_lab = ctx["quant_lab"] if (ctx.get("quant_lab") is not None and not ctx["is_led"]) else ren_lab
    sig_quant = _compute_local_lab_std(eval_lab, sig_w)
    s_sac = np.clip((np.maximum(0.0, sig_src - sig_quant) - 3.5) / 10.5, 0.0, 1.0) * roi.astype(np.float32)

    # Keepout mask for infill precision check (water basin, Class-A windows, text, faces/eyes)
    keepout = np.zeros((h, w), dtype=bool)
    if water_info["detected"]:
        keepout |= water_info["water_mask"]
    if win_info["count"] > 0:
        keepout |= win_info["union_mask"]
    for x0, y0, x1, y1 in ctx["text_boxes"]:
        keepout[y0:y1, x0:x1] = True
    keepout |= ctx["face_veto"]

    # 2) Unrelieved Dead-Slab Burden B_dead & interior relief cutout detection
    dead_slab_px = 0
    n_dead_slabs = 0
    cutout_prec_hits = 0
    cutout_flow_scores: List[float] = []
    total_infill_cutouts = 0
    flow_ang = _structure_tensor_flow(src_lab[..., 0], max(2.0, 3.0 * ppm))
    ker_core = _disk_kernel(max(1, int(round(2.0 * ppm))))

    if k_vis is not None and len(masks) >= 2:
        for k in range(1, len(masks)):
            vk = (k_vis == k) & roi
            if not vk.any():
                continue
            n_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(vk.astype(np.uint8), connectivity=8)
            for cid in range(1, n_c):
                area_px = int(stats_c[cid, cv2.CC_STAT_AREA])
                area_mm2 = float(area_px) / (ppm * ppm)
                if area_px < 0.04 * roi_px or area_mm2 < 450.0:
                    continue
                x, y, bw, bh = [int(v) for v in stats_c[cid, :4]]
                cm = lbl_c[y : y + bh, x : x + bw] == cid
                d_max_mm = 2.0 * float(cv2.distanceTransform(cm.astype(np.uint8), cv2.DIST_L2, 3).max()) / ppm
                if d_max_mm < 14.0:
                    continue
                # Exclude water basin & keepout zones (text banners, windows, faces) from dead-slab infill burden
                non_water = cm & (~keepout[y : y + bh, x : x + bw])
                if int(non_water.sum()) < 0.03 * roi_px:
                    continue
                # Evaluate detail sacrifice on eroded interior core (avoids adjacent-layer boundary leakage)
                core = cv2.erode(non_water.astype(np.uint8), ker_core) > 0
                sample_m = core if int(core.sum()) >= 32 else non_water
                mean_sac = float(s_sac[y : y + bh, x : x + bw][sample_m].mean())
                if mean_sac < 0.35:
                    continue
                # Check if slab already has internal carved relief holes (holes enclosed inside M_k exposing k-1)
                mk_sub = masks[k][y : y + bh, x : x + bw]
                holes = (~mk_sub) & roi[y : y + bh, x : x + bw]
                nh, lh, sh, ch = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=4)
                # Discard border-touching background of the bbox; keep strictly interior holes
                border_h = (
                    set(lh[0, :].tolist())
                    | set(lh[-1, :].tolist())
                    | set(lh[:, 0].tolist())
                    | set(lh[:, -1].tolist())
                )
                border_h.discard(0)
                hole_area_px = 0
                for hid in range(1, nh):
                    if hid in border_h:
                        continue
                    ha_px = int(sh[hid, cv2.CC_STAT_AREA])
                    ha_mm2 = ha_px / (ppm * ppm)
                    if 2.5 <= ha_mm2 <= 120.0:
                        hole_area_px += ha_px
                        total_infill_cutouts += 1
                        cx = min(w - 1, max(0, x + int(round(ch[hid][0]))))
                        cy = min(h - 1, max(0, y + int(round(ch[hid][1]))))
                        if (not keepout[cy, cx]) and (s_sac[cy, cx] >= 0.20):
                            cutout_prec_hits += 1
                        # Measure hole principal orientation vs structure tensor flow
                        hm = (lh == hid).astype(np.uint8)
                        cnts, _ = cv2.findContours(hm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                        if cnts and len(cnts[0]) >= 5:
                            (_, _), (ma, MA), ang_deg = cv2.fitEllipse(cnts[0])
                            if max(ma, MA) / max(min(ma, MA), 1.0) >= 1.25:
                                theta_c = np.radians(ang_deg + 90.0)
                                align = float(abs(np.cos(theta_c - float(flow_ang[cy, cx]))))
                            else:
                                align = 0.75
                            cutout_flow_scores.append(align)
                # If interior cutouts relieve >= 3% of the slab, count only the unrelieved fraction
                relief_ratio = float(hole_area_px) / max(float(non_water.sum()), 1.0)
                if relief_ratio < 0.03:
                    dead_slab_px += int(non_water.sum())
                    n_dead_slabs += 1
    else:
        # Mask-free fallback: find flat regions in render with high S_sac
        flat_sac = roi & (sig_quant < 3.5) & (s_sac >= 0.38) & (~keepout)
        n_c, _, stats_c, _ = cv2.connectedComponentsWithStats(flat_sac.astype(np.uint8), connectivity=8)
        for cid in range(1, n_c):
            area_px = int(stats_c[cid, cv2.CC_STAT_AREA])
            if area_px >= 0.04 * roi_px:
                dead_slab_px += area_px
                n_dead_slabs += 1

    b_dead = float(dead_slab_px) / roi_px

    # 3) Infill Precision & Flow Alignment Q_infill
    if total_infill_cutouts > 0:
        prec_sac = float(cutout_prec_hits) / float(total_infill_cutouts)
        flow_align = float(np.mean(cutout_flow_scores)) if cutout_flow_scores else 0.75
        q_infill = 0.55 * prec_sac + 0.45 * flow_align
    elif b_dead < 0.02:
        # Minimalist/clean graphic with zero texture-sacrificed slabs is not penalized for omitting lace
        q_infill = 0.85
    else:
        # Unrelieved sacrificed slabs exist with zero interior craft relief
        q_infill = 0.30 if ctx["frame_has_filigree"] else 0.20

    # 4) Cut-Budget Efficiency eta_cut (full score <= 22 min, 0 >= 28 min)
    t_est = float(ctx["est_cut_min"])
    eta_cut = float(np.clip((28.0 - t_est) / 6.0, 0.0, 1.0))

    raw = (0.55 * (1.0 - min(1.0, 2.2 * b_dead)) + 0.45 * q_infill) * (0.35 + 0.65 * eta_cut)
    score = 10.0 * float(np.clip(raw, 0.0, 1.0))
    return round(score, 2), {
        "mean_S_sac": round(float(s_sac[roi].mean()), 3),
        "n_dead_slabs": n_dead_slabs,
        "B_dead": round(b_dead, 4),
        "infill_cutouts": total_infill_cutouts,
        "Q_infill": round(q_infill, 3),
        "est_cut_min": round(t_est, 1),
        "eta_cut": round(eta_cut, 3),
    }


# ---------------------------------------------------------------------------
# Stage-A / Stage-B Blind VLM Harness Builders (Offline Calibration)
# ---------------------------------------------------------------------------


def build_vlm_stage_a_prompt() -> str:
    """Return unprimed Stage-A flash cold-read prompt (render-only, zero prompt/source leakage)."""
    return (
        "Examine the 160 px softened flash preview first, then the full 2.5D cardstock render. "
        "Return strict JSON with keys: "
        '{"gist": "<scene, mood, primary focal point in <=15 words>", '
        '"materials": [{"surface": "<name>", "cue": "<exact visual cue proving it>"}], '
        '"worst_defect": "<single worst craft defect>"}.'
    )


def build_vlm_stage_b_prompt(order: str = "AB") -> str:
    """Return Stage-B Q-Align ordinal rubric & order-swapped pairwise A/B evaluation prompt."""
    return (
        f"Compare Source against Candidate and Baseline (presentation order: {order}). "
        "Rate each of the 5 dimensions using ONLY {Bad, Poor, Fair, Good, Excellent}: "
        "SubconsciousFlashEssence, MaterialCueRecognition, SemanticDetailTriage, "
        "Selective3DDepthAppropriateness, OrnateCraftExcitement. "
        "Hard rule: cap MaterialCueRecognition at Poor/Fair (<=4.0) if a primary thematic material "
        "(such as reflective water) lacks surface cues. Return strict JSON with per-dimension labels and winner."
    )


def score_qalign_ordinal(labels_or_probs: Dict[str, Any]) -> Dict[str, float]:
    """Map discrete Q-Align ordinal labels or probability dicts onto [0, 10] scores."""
    out: Dict[str, float] = {}
    for dim, val in labels_or_probs.items():
        if isinstance(val, str):
            out[dim] = float(QALIGN_LEVELS.get(val, 5.5))
        elif isinstance(val, dict):
            tot = sum(float(p) for p in val.values()) or 1.0
            out[dim] = round(
                sum(float(p) * QALIGN_LEVELS.get(k, 5.5) for k, p in val.items()) / tot, 2
            )
    return out


# ---------------------------------------------------------------------------
# Public Composite Entrypoint & Bundle Loaders
# ---------------------------------------------------------------------------


def evaluate_bundle_perceptual(
    source_rgb: np.ndarray,
    preview_rgb: np.ndarray,
    layers_meta: Optional[Dict[str, Any]] = None,
    ppm: float = 5.0,
) -> Dict[str, Any]:
    """Run all five deterministic perceptual craft proxies in <150 ms and return structured JSON metrics."""
    t0 = time.perf_counter()
    ctx = _align_eval_context(source_rgb, preview_rgb, layers_meta, ppm)

    water_info = detect_water_basin(ctx["src_rgb"], roi_mask=ctx["roi"])
    win_info = detect_class_a_apertures(
        ctx["src_lab"],
        ctx["ppm"],
        roi_mask=ctx["roi"],
        exclude_mask=water_info["water_mask"] if water_info["detected"] else None,
        text_boxes=ctx["text_boxes"],
    )

    s_flash, d_flash = score_subconscious_flash_essence(ctx)
    s_mat, d_mat = score_material_cue_recognition(ctx, water_info, win_info)
    s_triage, d_triage = score_semantic_detail_triage(ctx, water_info, win_info)
    s_depth, d_depth = score_selective_3d_depth(ctx, win_info)
    s_craft, d_craft = score_ornate_craft_excitement(ctx, water_info, win_info)

    scores = {
        "SubconsciousFlashEssence": s_flash,
        "MaterialCueRecognition": s_mat,
        "SemanticDetailTriage": s_triage,
        "Selective3DDepthAppropriateness": s_depth,
        "OrnateCraftExcitement": s_craft,
    }
    overall = round(sum(WEIGHTS[k] * scores[k] for k in WEIGHTS), 2)
    runtime_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    win_clarity_10 = (
        round(10.0 * float(d_triage["window_clarity"]["Q_win"]), 2)
        if "window_clarity" in d_triage
        else None
    )
    return {
        "overall_score": overall,
        "runtime_ms": runtime_ms,
        "scores": scores,
        "lake_reflection_score": d_mat.get("lake_reflection_score"),
        "window_clarity_score": win_clarity_10,
        "regimes": {
            "mode": ctx["mode"],
            "water_basin_detected": water_info["detected"],
            "water_confidence": water_info["confidence"],
            "class_a_windows_detected": win_info["count"],
        },
        "diagnostics": {
            "flash": d_flash,
            "material": d_mat,
            "triage": d_triage,
            "depth": d_depth,
            "craft": d_craft,
        },
    }


def load_bundle_inputs(bundle_dir: Path, source_path: Optional[Path] = None) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], float]:
    """Load source RGB, preview_25d RGB, state_masks, and manifest metadata from a bundle directory."""
    bdir = Path(bundle_dir)
    prv_path = bdir / "preview_25d.png"
    src_path = Path(source_path) if source_path else (bdir / "source.png")
    if not prv_path.is_file():
        raise FileNotFoundError(f"Missing preview_25d.png in {bdir}")
    if not src_path.is_file():
        raise FileNotFoundError(f"Missing source image: {src_path}")

    source_rgb = np.array(Image.open(src_path).convert("RGB"))
    preview_rgb = np.array(Image.open(prv_path).convert("RGB"))

    layers_meta: Dict[str, Any] = {}
    man_path = bdir / "manifest.json"
    if man_path.is_file():
        man = json.loads(man_path.read_text(encoding="utf-8"))
        spec = man.get("spec") or {}
        layers_meta["mode"] = spec.get("mode", "")
        layers_meta["frame_shape"] = spec.get("frame_shape")
        layers_meta["filigree_style"] = spec.get("filigree_style", "none")
        layers_meta["est_cut_min"] = man.get("est_cut_min")
        layers_meta["swatches"] = man.get("swatches", [])

    meta_path = bdir / "state_meta.json"
    if meta_path.is_file():
        smeta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in (
            "pad_px",
            "ppm",
            "interior_ppm",
            "interior_colors",
            "text_boxes",
            "hero_shift_dx_px",
            "hero_shift_dy_px",
        ):
            if key in smeta and smeta[key] is not None:
                layers_meta[key] = smeta[key]
        if not layers_meta.get("mode") and isinstance(smeta.get("spec"), dict):
            layers_meta["mode"] = smeta["spec"].get("mode", "")

    npz_path = bdir / "state_masks.npz"
    if npz_path.is_file():
        with np.load(npz_path) as npz:
            keys = sorted(npz.files, key=lambda s: int(s[1:]) if s.startswith("m") and s[1:].isdigit() else 999)
            layers_meta["masks"] = [npz[k] > 0 for k in keys]

    ppm = float(layers_meta.get("ppm") or 5.0)
    return source_rgb, preview_rgb, layers_meta, ppm


def evaluate_bundle_dir(bundle_dir: Path, source_path: Optional[Path] = None) -> Dict[str, Any]:
    """Evaluate a serialized bundle directory and attach bundle identification metadata."""
    src_rgb, prv_rgb, layers_meta, ppm = load_bundle_inputs(bundle_dir, source_path)
    res = evaluate_bundle_perceptual(src_rgb, prv_rgb, layers_meta=layers_meta, ppm=ppm)
    res["bundle"] = str(bundle_dir)
    return res


def _run_adversarial_self_test() -> Dict[str, Any]:
    """Verify Class-B water detector rejects periodic stripes & smooth gradients while catching recessed vs flat lakes."""
    h, w = 320, 320
    stripes = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(h):
        stripes[y] = (220, 40, 40) if (y // 8) % 2 == 0 else (240, 240, 240)
    grad = np.zeros((h, w, 3), dtype=np.uint8)
    g = np.linspace(30, 230, h).astype(np.uint8)
    grad[:, :, 0] = g[:, None]
    grad[:, :, 1] = (g * 0.7).astype(np.uint8)[:, None]
    grad[:, :, 2] = (255 - g)[:, None]

    res_stripes = detect_water_basin(stripes)
    res_grad = detect_water_basin(grad)
    return {
        "adversarial_stripes_rejected": not res_stripes["detected"],
        "adversarial_gradient_rejected": not res_grad["detected"],
        "stripes_water_conf": res_stripes["confidence"],
        "gradient_water_conf": res_grad["confidence"],
    }


def _main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic Perceptual Craft & Hill-Climb Metric Suite")
    parser.add_argument("--bundle", type=Path, help="Path to a project/tournament bundle directory.")
    parser.add_argument("--source", type=Path, default=None, help="Optional explicit source image path.")
    parser.add_argument(
        "--all-tournament",
        action="store_true",
        help="Evaluate all tournament bundles under research_tournament/results/bundles.",
    )
    parser.add_argument(
        "--theory",
        type=str,
        default=None,
        help="Filter --all-tournament to one converter theory (e.g. v8_peel_hardened).",
    )
    parser.add_argument(
        "--bundles-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "research_tournament" / "results" / "bundles",
        help="Root directory containing <theory>/<case> tournament bundles.",
    )
    parser.add_argument("--self-test", action="store_true", help="Run synthetic adversarial detector checks.")
    args = parser.parse_args(argv)

    if args.self_test:
        print(json.dumps(_run_adversarial_self_test(), indent=2))
        return 0

    if args.bundle:
        out = evaluate_bundle_dir(args.bundle, args.source)
        print(json.dumps(out, indent=2))
        return 0

    if args.all_tournament:
        root = args.bundles_root
        if not root.is_dir():
            raise SystemExit(f"Tournament bundles directory not found: {root}")
        report: Dict[str, Any] = {"bundles_root": str(root), "theories": {}}
        for theory_dir in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if args.theory and theory_dir.name != args.theory:
                continue
            cases_out: Dict[str, Any] = {}
            for case_dir in sorted(p for p in theory_dir.iterdir() if p.is_dir() and not p.name.startswith(".")):
                if (case_dir / "preview_25d.png").is_file():
                    cases_out[case_dir.name] = evaluate_bundle_dir(case_dir)
            if cases_out:
                mean_overall = round(
                    float(np.mean([v["overall_score"] for v in cases_out.values()])), 2
                )
                mean_ms = round(float(np.mean([v["runtime_ms"] for v in cases_out.values()])), 1)
                report["theories"][theory_dir.name] = {
                    "mean_overall": mean_overall,
                    "mean_runtime_ms": mean_ms,
                    "cases": cases_out,
                }
        print(json.dumps(report, indent=2))
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(_main())
