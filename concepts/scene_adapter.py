"""Isolated Concept 8: SceneAdapter — Book-to-Movie semantic cardstock adaptation (Director + Realizer)."""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from contracts import (
    AdaptationPlan,
    CraftSpec,
    normalize_hex_color,
    pick_gemini_aspect_ratio,
    prompt_requests_pen_accents,
    total_layer_overhead,
    validate_and_normalize_spec,
)
from vendor.py.semantic_adaptation_director import (
    _aperture_geometry_mm,
    _bbox_clipped_fraction,
    _check_aperture_hero_clipping,
    _is_backdrop_hero_entry,
    _normalize_bbox_1000,
    build_adaptation_plan,
    realize_adapted_artwork,
)
from vendor.py.semantic_layer_peeler import peel_semantic_depth_map
from vendor.py.shadowbox_swarm_personas import (
    detect_gemini_capabilities,
    render_layer_contact_sheet,
    run_swarm_round,
)


_FRAMED_MODES = ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
_ACTIVE_FRAME_SHAPES = ("arch", "oval", "scalloped")
FLATNESS_PURITY_MIN_PCT: float = 86.0
FLATNESS_PURITY_MAX_DE: float = 12.0
FLATNESS_PURITY_6DE_MIN_PCT: float = 70.0
FLATNESS_PURITY_STRICT_DE: float = 6.0
FLATNESS_SEVERE_12DE_PCT: float = 78.0
FLATNESS_SEVERE_6DE_PCT: float = 55.0
APERTURE_SAFE_BREATHING_FRAC: float = 0.025
APERTURE_OVAL_BREATHING_FRAC: float = 0.05
APERTURE_SCALLOPED_BREATHING_FRAC: float = 0.05
APERTURE_ARCH_APEX_Y_FRAC: float = 0.14
APERTURE_SPANDREL_NONBG_MAX_FRAC: float = 0.12
APERTURE_HERO_BBOX_MAX_CLIP_FRAC: float = 0.10


def _is_better_swatch_purity(
    cand_12: float,
    cand_6: float,
    cur_12: float,
    cur_6: float,
) -> bool:
    """Return True when candidate swatch purity meaningfully improves over the current render."""
    cand_score = 0.55 * float(cand_6) + 0.45 * float(cand_12)
    cur_score = 0.55 * float(cur_6) + 0.45 * float(cur_12)
    if abs(cand_score - cur_score) > 1e-6:
        return cand_score > cur_score
    return (cand_6, cand_12) > (cur_6, cur_12)


def _compute_swatch_purity_pct(
    img_rgb: np.ndarray,
    z_planes: Any,
    *,
    max_de: float = FLATNESS_PURITY_MAX_DE,
    fg_mask: Optional[np.ndarray] = None,
) -> float:
    """Return percentage (0..100) of sampled pixels within <= max_de CIE Lab of assigned palette swatches."""
    if not z_planes or img_rgb is None or img_rgb.ndim != 3 or img_rgb.shape[2] < 3:
        return 100.0
    pal_rgb_list = []
    for p in z_planes:
        if not isinstance(p, dict):
            continue
        hx = str(p.get("swatch_hex") or "").strip().lstrip("#")
        if len(hx) == 6:
            try:
                pal_rgb_list.append((int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)))
            except ValueError:
                continue
    if not pal_rgb_list:
        return 100.0

    arr = np.asarray(img_rgb[:, :, :3])
    if arr.dtype == np.uint8:
        rgb_u8 = arr
    else:
        f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if f.size > 0 and float(f.max()) <= 1.0 and float(f.min()) >= 0.0:
            f = f * 255.0
        rgb_u8 = np.clip(np.round(f), 0.0, 255.0).astype(np.uint8)

    h, w = rgb_u8.shape[:2]
    stride = max(1, max(h, w) // 256)
    sampled = rgb_u8[::stride, ::stride]
    lab_img = cv2.cvtColor(sampled.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    if fg_mask is not None and fg_mask.shape == (h, w):
        fg_sub = np.asarray(fg_mask[::stride, ::stride], dtype=bool)
        pixels_lab = lab_img[fg_sub] if fg_sub.any() else lab_img.reshape(-1, 3)
    else:
        pixels_lab = lab_img.reshape(-1, 3)
    if pixels_lab.shape[0] == 0:
        return 100.0

    pal_u8 = np.array(pal_rgb_list, dtype=np.uint8).reshape(1, -1, 3)
    pal_lab = cv2.cvtColor(pal_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
    dists = np.linalg.norm(pixels_lab[:, None, :] - pal_lab[None, :, :], axis=2)
    min_d = dists.min(axis=1)
    return round(float((min_d <= float(max_de)).mean() * 100.0), 1)


def _compute_interior_layer_budget(spec: CraftSpec) -> int:
    """Compute interior Z-plane count after reserving MatFrame and welded greeting-plaque layers."""
    overhead = total_layer_overhead(spec.mode, spec.frame_shape, spec.custom_text)
    interior = int(spec.max_layers) - int(overhead)
    return max(4, min(16, interior))


def _estimate_frame_border_mm(
    mode: str,
    w_mm: float,
    h_mm: float,
    frame_shape: Optional[str],
) -> float:
    """Estimate active MatFrame outer border width (mm) from dimensions and frame shape."""
    sh = str(frame_shape or "").strip().lower()
    if mode not in _FRAMED_MODES or sh not in _ACTIVE_FRAME_SHAPES:
        return 0.0
    wf, hf = float(w_mm), float(h_mm)
    pad_mm = min(5.0, 0.15 * min(wf, hf))
    in_min = max(10.0, min(wf, hf) - 2.0 * pad_mm)
    if sh == "arch":
        base_margin = 7.5 if in_min >= 150.0 else 9.5
        expand = 3.0 if 105.0 <= in_min < 150.0 else 0.0
    elif sh == "oval":
        base_margin = 10.0
        expand = 1.8 if 105.0 <= in_min < 150.0 else 0.0
    else:
        base_margin = 10.0
        expand = 3.6 if 105.0 <= in_min < 150.0 else 0.0
    border = pad_mm + max(2.0, base_margin - expand)
    return round(min(border, 0.25 * min(wf, hf)), 1)


def _build_aperture_spandrel_masks(
    h: int,
    w: int,
    frame_shape: str,
    frame_border_mm: float,
    w_mm: float,
    h_mm: float,
    *,
    breathing_frac: float = APERTURE_SAFE_BREATHING_FRAC,
) -> Tuple[Tuple[float, float, float, float, float, float], np.ndarray, np.ndarray, List[Tuple[str, np.ndarray]]]:
    """Build exact analytical arch/oval/scalloped physical aperture, breathing-safe mask, and clipped spandrel masks."""
    geom = _aperture_geometry_mm(frame_shape, frame_border_mm, w_mm, h_mm)
    in_w_mm, in_h_mm, rx, ry, arch_ry, _ = geom
    ys = (np.arange(h, dtype=np.float32) + 0.5) / float(h)
    xs = (np.arange(w, dtype=np.float32) + 0.5) / float(w)
    dx_mm = (xs[None, :] - 0.5) * in_w_mm
    dy_mm = (ys[:, None] - 0.5) * in_h_mm

    def _eval_mask(shrink: float) -> Tuple[np.ndarray, float]:
        rx_e = max(6.0, rx * (1.0 - shrink))
        ry_e = max(6.0, ry * (1.0 - shrink))
        if frame_shape == "oval":
            return ((dx_mm / rx_e) ** 2 + (dy_mm / ry_e) ** 2) <= 1.0, 0.0
        if frame_shape == "scalloped":
            ang = np.arctan2(dy_mm, dx_mm)
            ell_r = np.hypot(dx_mm / rx_e, dy_mm / ry_e)
            wave = 1.0 + (2.6 / max(min(rx_e, ry_e), 10.0)) * np.abs(np.sin(12.0 * ang))
            return (ell_r <= (0.94 * wave)), 0.0
        ary_e = max(6.0, arch_ry * (1.0 - shrink))
        acy_e = -ry_e + ary_e
        in_rect = (np.abs(dx_mm) <= rx_e) & (dy_mm >= acy_e) & (dy_mm <= ry_e)
        in_top = (dy_mm < acy_e) & (((dx_mm / rx_e) ** 2 + ((dy_mm - acy_e) / ary_e) ** 2) <= 1.0)
        return in_rect | in_top, acy_e

    ap_raw, _ = _eval_mask(0.0)
    ap_safe, acy_safe = _eval_mask(float(breathing_frac))
    if frame_shape == "arch":
        sp_all = (~ap_safe) & (dy_mm < acy_safe)
        spandrels = [
            ("TL", sp_all & (dx_mm < 0.0)),
            ("TR", sp_all & (dx_mm >= 0.0)),
        ]
    else:
        sp_all = ~ap_safe
        spandrels = [
            ("TL", sp_all & (dy_mm < 0.0) & (dx_mm < 0.0)),
            ("TR", sp_all & (dy_mm < 0.0) & (dx_mm >= 0.0)),
            ("BL", sp_all & (dy_mm >= 0.0) & (dx_mm < 0.0)),
            ("BR", sp_all & (dy_mm >= 0.0) & (dx_mm >= 0.0)),
        ]
    return geom, ap_raw, ap_safe, spandrels


def _detect_spandrel_clipping_signals(
    small_rgb: np.ndarray,
    plan: Dict[str, Any],
    ap_safe: np.ndarray,
    spandrels: List[Tuple[str, np.ndarray]],
    *,
    ap_raw: Optional[np.ndarray] = None,
    min_out_frac: float = 0.10,
) -> Tuple[float, np.ndarray]:
    """Measure max spandrel non-background fraction and extract compact non-edge focal objects straddling the bezel."""
    h, w = small_rgb.shape[:2]
    total_px = float(max(1, h * w))
    min_obj_px = max(12, int(0.0015 * total_px))
    max_obj_px = int(0.18 * total_px)
    lab = cv2.cvtColor(small_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    sp_union = np.zeros((h, w), dtype=bool)
    for _, sm in spandrels:
        sp_union |= sm

    edge_border = np.zeros((h, w), dtype=bool)
    edge_border[0, :] = edge_border[-1, :] = edge_border[:, 0] = edge_border[:, -1] = True

    def _collect_straddling(bin_mask: np.ndarray, sp_mask: np.ndarray, out_mask: np.ndarray) -> None:
        if not (bin_mask & sp_mask).any():
            return
        n_cc, cc, st, _ = cv2.connectedComponentsWithStats(bin_mask.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            area = int(st[cid, cv2.CC_STAT_AREA])
            if area < min_obj_px or area > max_obj_px:
                continue
            comp = cc == cid
            if (comp & edge_border).any():
                continue
            out_px = int((comp & sp_mask).sum())
            in_px = int((comp & ap_safe).sum())
            vis_px = int((comp & ap_raw).sum()) if ap_raw is not None else in_px
            if out_px > 0 and (in_px > 0 or vis_px > 0) and (float(out_px) / float(area)) >= float(min_out_frac):
                out_mask |= comp

    max_sp_frac = 0.0
    focal_mask = np.zeros((h, w), dtype=bool)
    ph = max(4, h // 25)
    pw = max(4, w // 25)
    for cname, sm in spandrels:
        if not sm.any():
            continue
        if cname == "TL":
            cp = lab[:ph, :pw]
        elif cname == "TR":
            cp = lab[:ph, -pw:]
        elif cname == "BL":
            cp = lab[-ph:, :pw]
        else:
            cp = lab[-ph:, -pw:]
        cmed = np.median(cp.reshape(-1, 3), axis=0)
        non_bg = np.linalg.norm(lab - cmed[None, None, :], axis=2) > 18.0
        sp_frac = float((non_bg & sm).sum()) / float(sm.sum())
        max_sp_frac = max(max_sp_frac, sp_frac)
        _collect_straddling(non_bg, sm, focal_mask)

    pal_rgb: List[Tuple[int, int, int]] = []
    pal_roles: List[str] = []
    pal_is_mp: List[bool] = []
    for p in (plan.get("z_planes") or []):
        if not isinstance(p, dict):
            continue
        hx = str(p.get("swatch_hex") or "").strip().lstrip("#")
        if len(hx) == 6:
            try:
                pal_rgb.append((int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)))
                pal_roles.append(str(p.get("role") or "").lower())
                pal_is_mp.append(
                    bool(p.get("allow_multipiece"))
                    or str(p.get("anchor_mode") or "").strip().lower() == "multipiece_applique"
                )
            except ValueError:
                continue
    if pal_rgb:
        pal_u8 = np.array(pal_rgb, dtype=np.uint8).reshape(1, -1, 3)
        pal_lab = cv2.cvtColor(pal_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
        flat_lab = lab.reshape(-1, 3)
        dists = np.linalg.norm(flat_lab[:, None, :] - pal_lab[None, :, :], axis=2)
        min_d = dists.min(axis=1).reshape(h, w)
        nearest_idx = np.argmin(dists, axis=1).reshape(h, w)
        for pi in range(len(pal_rgb)):
            skip_toks = (
                ("pine", "foliage", "bough", "branch", "sky", "backdrop", "night")
                if pal_is_mp[pi]
                else ("pine", "holly", "foliage", "bough", "leaf", "leaves", "branch", "sky", "backdrop", "night")
            )
            if any(tok in pal_roles[pi] for tok in skip_toks):
                continue
            swatch_m = (nearest_idx == pi) & (min_d <= 22.0)
            _collect_straddling(swatch_m, sp_union, focal_mask)

    return max_sp_frac, focal_mask


def _detect_arch_apex_clipping(
    small_rgb: np.ndarray,
    ap_raw: np.ndarray,
    ap_safe: np.ndarray,
) -> Tuple[float, np.ndarray]:
    """Detect localized upper-center artwork (e.g. top wreaths/frames) clipped at the arch apex (y < 14%)."""
    h, w = small_rgb.shape[:2]
    apex_y = max(4, int(round(APERTURE_ARCH_APEX_Y_FRAC * float(h))))
    x0 = int(round(0.22 * float(w)))
    x1 = int(round(0.78 * float(w)))
    if x1 <= x0:
        return 0.0, np.zeros((h, w), dtype=bool)

    lab = cv2.cvtColor(small_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    ph = max(4, h // 25)
    pw = max(4, w // 25)
    tl_med = np.median(lab[:ph, :pw].reshape(-1, 3), axis=0)
    tr_med = np.median(lab[:ph, -pw:].reshape(-1, 3), axis=0)
    d_tl = np.linalg.norm(lab - tl_med[None, None, :], axis=2)
    d_tr = np.linalg.norm(lab - tr_med[None, None, :], axis=2)
    non_bg = np.minimum(d_tl, d_tr) > 18.0

    apex_band = np.zeros((h, w), dtype=bool)
    apex_band[:apex_y, x0:x1] = True
    apex_clip_zone = apex_band & (~ap_safe)
    if not apex_clip_zone.any():
        return 0.0, np.zeros((h, w), dtype=bool)

    side_bot_border = np.zeros((h, w), dtype=bool)
    side_bot_border[-1, :] = side_bot_border[:, 0] = side_bot_border[:, -1] = True
    min_obj_px = max(12, int(0.0015 * float(h * w)))
    max_obj_px = int(0.22 * float(h * w))

    apex_focal = np.zeros((h, w), dtype=bool)
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(non_bg.astype(np.uint8), connectivity=8)
    for cid in range(1, n_cc):
        area = int(st[cid, cv2.CC_STAT_AREA])
        bw = int(st[cid, cv2.CC_STAT_WIDTH])
        if area < min_obj_px or area > max_obj_px or float(bw) >= 0.72 * float(w):
            continue
        comp = cc == cid
        if (comp & side_bot_border).any():
            continue
        out_apex = int((comp & apex_clip_zone).sum())
        in_vis = int((comp & ap_raw).sum())
        if out_apex > 0 and in_vis > 0 and (float(out_apex) / float(area)) >= 0.08:
            apex_focal |= comp

    apex_clip_frac = float((apex_focal & apex_clip_zone).sum()) / float(max(1, int(apex_clip_zone.sum())))
    return apex_clip_frac, apex_focal


def _detect_backdrop_rgb(
    img_rgb: np.ndarray,
    plan: Optional[Dict[str, Any]] = None,
) -> Tuple[int, int, int]:
    """Detect dominant sky/backdrop RGB from outer corners and planned backdrop swatches (never edge foliage)."""
    h, w = img_rgb.shape[:2]
    ph = max(4, h // 25)
    pw = max(4, w // 25)
    corner_patches = [
        img_rgb[:ph, :pw].reshape(-1, 3),
        img_rgb[:ph, -pw:].reshape(-1, 3),
        img_rgb[-ph:, :pw].reshape(-1, 3),
        img_rgb[-ph:, -pw:].reshape(-1, 3),
    ]
    corner_meds = [np.round(np.median(p, axis=0)).astype(np.uint8) for p in corner_patches]

    # Prefer planned backdrop/sky plane (e.g. z=1 night sky or z=0 pond) when it represents >=12% of the outer rim.
    if isinstance(plan, dict) and isinstance(plan.get("z_planes"), list):
        _bg_tokens = ("sky", "night", "twilight", "dusk", "water", "ocean", "pond", "backdrop", "background", "horizon")
        z_planes = [p for p in plan["z_planes"] if isinstance(p, dict)]
        cand_bg_rgbs: List[Tuple[int, Tuple[int, int, int]]] = []
        for idx, p in enumerate(z_planes[:3]):
            hx = str(p.get("swatch_hex") or "").strip().lstrip("#")
            if len(hx) != 6:
                continue
            try:
                rgb_p = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
            except ValueError:
                continue
            role_l = str(p.get("role") or "").lower()
            is_bg_role = any(tok in role_l for tok in _bg_tokens)
            prio = 0 if (idx == 1 and is_bg_role) else (1 if is_bg_role else (2 if idx <= 1 else 3))
            cand_bg_rgbs.append((prio, rgb_p))
        if cand_bg_rgbs:
            cand_bg_rgbs.sort(key=lambda item: item[0])
            rim = np.concatenate(
                [
                    img_rgb[:ph, :, :3].reshape(-1, 3),
                    img_rgb[-ph:, :, :3].reshape(-1, 3),
                    img_rgb[:, :pw, :3].reshape(-1, 3),
                    img_rgb[:, -pw:, :3].reshape(-1, 3),
                ],
                axis=0,
            )
            stride = max(1, len(rim) // 1024)
            rim_s = rim[::stride]
            rim_lab = cv2.cvtColor(rim_s.reshape(1, -1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
            for _, rgb_p in cand_bg_rgbs:
                p_lab = cv2.cvtColor(
                    np.array([[rgb_p]], dtype=np.uint8).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab
                )[0, 0]
                near_frac = float((np.linalg.norm(rim_lab - p_lab[None, :], axis=1) <= 18.0).mean())
                if near_frac >= 0.12:
                    return rgb_p

    # Fallback: pick the most consensus pair among the 4 corners so green top-corner pine boughs don't pollute sky fill.
    best_pair = (0, 1)
    best_dist = float("inf")
    for i in range(4):
        for j in range(i + 1, 4):
            d = float(np.linalg.norm(corner_meds[i].astype(np.float32) - corner_meds[j].astype(np.float32)))
            if d < best_dist:
                best_dist = d
                best_pair = (i, j)
    if best_dist <= 35.0:
        merged = np.concatenate([corner_patches[best_pair[0]], corner_patches[best_pair[1]]], axis=0)
        bg = np.round(np.median(merged, axis=0)).astype(np.uint8)
        return int(bg[0]), int(bg[1]), int(bg[2])
    all_c = np.concatenate(corner_patches, axis=0)
    bg = np.round(np.median(all_c, axis=0)).astype(np.uint8)
    return int(bg[0]), int(bg[1]), int(bg[2])


def _scale_centered_with_replicate(
    img_rgb: np.ndarray,
    scale: float,
    *,
    top_center_bg_fill: bool = False,
    border_rgb: Optional[Tuple[int, int, int]] = None,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Scale img_rgb inward via INTER_NEAREST centered in its canvas and pad margins with constant backdrop RGB."""
    h, w = img_rgb.shape[:2]
    nh = max(16, min(h, int(round(float(h) * float(scale)))))
    nw = max(16, min(w, int(round(float(w) * float(scale)))))
    small = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_NEAREST)
    pad_t = (h - nh) // 2
    pad_b = h - nh - pad_t
    pad_l = (w - nw) // 2
    pad_r = w - nw - pad_l
    bg_rgb = border_rgb if border_rgb is not None else _detect_backdrop_rgb(img_rgb)
    out = cv2.copyMakeBorder(
        small,
        pad_t,
        pad_b,
        pad_l,
        pad_r,
        cv2.BORDER_CONSTANT,
        value=(int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2])),
    )
    affine = (float(pad_t) / float(h), float(nh) / float(h), float(pad_l) / float(w), float(nw) / float(w))
    return np.ascontiguousarray(out, dtype=np.uint8), affine


def _transform_focal_heroes_bboxes(
    heroes: Any,
    affine: Tuple[float, float, float, float],
) -> List[Dict[str, Any]]:
    """Transform non-backdrop focal_heroes bbox_1000 entries by the exact centered inset affine transform."""
    if not isinstance(heroes, list):
        return []
    oy, sy, ox, sx = affine
    out: List[Dict[str, Any]] = []
    for item in heroes:
        if not isinstance(item, dict):
            continue
        rec = dict(item)
        bb = _normalize_bbox_1000(rec.get("bbox_1000"))
        if bb is not None and not _is_backdrop_hero_entry(rec, bb):
            ny0 = max(0, min(996, int(round(oy * 1000.0 + sy * float(bb[0])))))
            nx0 = max(0, min(996, int(round(ox * 1000.0 + sx * float(bb[1])))))
            ny1 = max(ny0 + 4, min(1000, int(round(oy * 1000.0 + sy * float(bb[2])))))
            nx1 = max(nx0 + 4, min(1000, int(round(ox * 1000.0 + sx * float(bb[3])))))
            rec.setdefault("pre_inset_bbox_1000", list(bb))
            rec["bbox_1000"] = [ny0, nx0, ny1, nx1]
            rec["aperture_inset_applied"] = True
        out.append(rec)
    return out


def _apply_aperture_safe_inset_if_clipped(
    adapted_rgb: np.ndarray,
    plan: Dict[str, Any],
    *,
    frame_shape: str,
    frame_border_mm: float,
    w_mm: float,
    h_mm: float,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Inset arch/oval/scalloped adapted artwork inward when focal content protrudes into clipped spandrels or arch apex."""
    sh = str(frame_shape or "").strip().lower()
    plan_in = dict(plan or {})
    if (
        sh not in ("arch", "oval", "scalloped")
        or adapted_rgb is None
        or adapted_rgb.ndim != 3
        or adapted_rgb.shape[0] < 16
        or adapted_rgb.shape[1] < 16
    ):
        return adapted_rgb, plan_in, {
            "applied": False,
            "scale": 1.0,
            "frame_shape": sh or "none",
            "trigger_reasons": [],
        }

    h, w = adapted_rgb.shape[:2]
    ds_scale = min(1.0, 256.0 / float(max(h, w)))
    sh_ds = max(32, int(round(h * ds_scale)))
    sw_ds = max(32, int(round(w * ds_scale)))
    small_rgb = (
        cv2.resize(adapted_rgb[:, :, :3], (sw_ds, sh_ds), interpolation=cv2.INTER_NEAREST)
        if ds_scale < 1.0
        else adapted_rgb[:, :, :3]
    )
    if sh == "oval":
        eff_breathing_frac = APERTURE_OVAL_BREATHING_FRAC
    elif sh == "scalloped":
        eff_breathing_frac = APERTURE_SCALLOPED_BREATHING_FRAC
    else:
        eff_breathing_frac = APERTURE_SAFE_BREATHING_FRAC
    geom, ap_raw, ap_safe, spandrels = _build_aperture_spandrel_masks(
        sh_ds, sw_ds, sh, frame_border_mm, w_mm, h_mm, breathing_frac=eff_breathing_frac
    )
    _, _, rx, ry, _, _ = geom
    breathing_mm = eff_breathing_frac * min(rx, ry)
    hero_clip_thr = 0.04 if sh in ("oval", "scalloped") else APERTURE_HERO_BBOX_MAX_CLIP_FRAC

    declared_hero_bboxes: List[List[int]] = []
    clipped_hero_bboxes: List[List[int]] = []
    max_hero_clip = 0.0
    for h_item in (plan_in.get("focal_heroes") or []):
        if not isinstance(h_item, dict):
            continue
        bb = _normalize_bbox_1000(h_item.get("bbox_1000"))
        if bb is None or _is_backdrop_hero_entry(h_item, bb):
            continue
        declared_hero_bboxes.append(bb)
        frac = _bbox_clipped_fraction(bb, sh, geom, inset_mm=breathing_mm)
        max_hero_clip = max(max_hero_clip, frac)
        if frac > hero_clip_thr:
            clipped_hero_bboxes.append(bb)

    has_declared_heroes = bool(declared_hero_bboxes)
    if has_declared_heroes:
        # When explicit focal_heroes bboxes exist, evaluate clipping primarily against declared focal heroes so
        # edge-bleeding decorative foliage/pine boughs meant to tuck behind the frame bezel never trigger global shrinkage;
        # however on oval/scalloped shadowboxes, also guard non-foliage swatches (baubles, snowflakes) visibly straddling spandrels!
        max_sp_frac = 0.0
        focal_mask = np.zeros((sh_ds, sw_ds), dtype=bool)
        if sh in ("oval", "scalloped"):
            _, _sp_focal = _detect_spandrel_clipping_signals(
                small_rgb,
                plan_in,
                ap_safe,
                spandrels,
                ap_raw=ap_raw,
                min_out_frac=0.06,
            )
            # Keep only pixel-level non-foliage swatch straddling objects (ignoring generic corner non-bg leaves)
            focal_mask = np.zeros((sh_ds, sw_ds), dtype=bool)
            if (plan_in.get("z_planes")):
                _lab_s = cv2.cvtColor(small_rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
                _pal_rgb, _pal_roles, _pal_mp = [], [], []
                for _p in (plan_in.get("z_planes") or []):
                    if isinstance(_p, dict):
                        _hx = str(_p.get("swatch_hex") or "").strip().lstrip("#")
                        if len(_hx) == 6:
                            try:
                                _pal_rgb.append((int(_hx[0:2], 16), int(_hx[2:4], 16), int(_hx[4:6], 16)))
                                _pal_roles.append(str(_p.get("role") or "").lower())
                                _pal_mp.append(
                                    bool(_p.get("allow_multipiece"))
                                    or str(_p.get("anchor_mode") or "").strip().lower() == "multipiece_applique"
                                )
                            except ValueError:
                                pass
                if _pal_rgb:
                    _pu8 = np.array(_pal_rgb, dtype=np.uint8).reshape(1, -1, 3)
                    _plab = cv2.cvtColor(_pu8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
                    _ds = np.linalg.norm(_lab_s.reshape(-1, 3)[:, None, :] - _plab[None, :, :], axis=2)
                    _md = _ds.min(axis=1).reshape(sh_ds, sw_ds)
                    _ni = np.argmin(_ds, axis=1).reshape(sh_ds, sw_ds)
                    _sp_u = np.zeros((sh_ds, sw_ds), dtype=bool)
                    for _, _sm in spandrels:
                        _sp_u |= _sm
                    for _pi in range(len(_pal_rgb)):
                        _skip_t = (
                            ("pine", "foliage", "bough", "branch", "sky", "backdrop", "night")
                            if _pal_mp[_pi]
                            else ("pine", "holly", "foliage", "bough", "leaf", "leaves", "branch", "sky", "backdrop", "night")
                        )
                        if any(tok in _pal_roles[_pi] for tok in _skip_t):
                            continue
                        _swm = (_ni == _pi) & (_md <= 22.0) & _sp_focal
                        if (_swm & _sp_u).any() and (_swm & ap_safe).any():
                            focal_mask |= _swm
        apex_clip_frac = 0.0
        apex_triggered = False
        has_focal = bool(focal_mask.any())
        reasons: List[str] = []
        if max_hero_clip > hero_clip_thr:
            reasons.append(f"hero_bbox_clipped={max_hero_clip * 100.0:.1f}%")
        if has_focal:
            reasons.append(f"oval_spandrel_swatch_px={int(focal_mask.sum())}")
    else:
        max_sp_frac, focal_mask = _detect_spandrel_clipping_signals(
            small_rgb,
            plan_in,
            ap_safe,
            spandrels,
            ap_raw=ap_raw,
            min_out_frac=(0.04 if sh in ("oval", "scalloped") else 0.10),
        )
        apex_clip_frac = 0.0
        apex_triggered = False
        if sh == "arch":
            apex_clip_frac, apex_focal = _detect_arch_apex_clipping(small_rgb, ap_raw, ap_safe)
            if apex_clip_frac > 0.10 or apex_focal.any():
                apex_triggered = True
                focal_mask = focal_mask | apex_focal

        has_focal = bool(focal_mask.any())
        reasons = []
        if max_sp_frac > APERTURE_SPANDREL_NONBG_MAX_FRAC:
            reasons.append(f"spandrel_nonbg={max_sp_frac * 100.0:.1f}%")
        if apex_triggered:
            reasons.append(f"arch_apex_nonbg={apex_clip_frac * 100.0:.1f}%")
        if max_hero_clip > hero_clip_thr:
            reasons.append(f"hero_bbox_clipped={max_hero_clip * 100.0:.1f}%")
        if has_focal:
            reasons.append(f"straddling_focal_px={int(focal_mask.sum())}")

    if not reasons:
        return adapted_rgb, plan_in, {
            "applied": False,
            "scale": 1.0,
            "frame_shape": sh,
            "breathing_margin_pct": round(eff_breathing_frac * 100.0, 1),
            "max_spandrel_nonbg_pct": round(max_sp_frac * 100.0, 1),
            "max_hero_bbox_clip_pct": round(max_hero_clip * 100.0, 1),
            "trigger_reasons": [],
        }

    if sh == "arch":
        ladder = (0.90, 0.88, 0.86, 0.84, 0.82) if apex_triggered else (0.90, 0.88, 0.86)
    elif sh == "scalloped":
        ladder = (0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82)
    else:
        ladder = (0.94, 0.92, 0.90, 0.88, 0.86, 0.84)
    if has_focal or clipped_hero_bboxes:
        chosen_scale = ladder[-1]
        for cand in ladder:
            ok_focal = True
            if has_focal:
                nh_d = max(8, int(round(sh_ds * cand)))
                nw_d = max(8, int(round(sw_ds * cand)))
                fm_s = cv2.resize(focal_mask.astype(np.uint8), (nw_d, nh_d), interpolation=cv2.INTER_NEAREST)
                pt_d = (sh_ds - nh_d) // 2
                pl_d = (sw_ds - nw_d) // 2
                fm_pad = (
                    cv2.copyMakeBorder(
                        fm_s, pt_d, sh_ds - nh_d - pt_d, pl_d, sw_ds - nw_d - pl_d, cv2.BORDER_CONSTANT, value=0
                    )
                    > 0
                )
                denom = max(1, int(fm_pad.sum()))
                raw_clip = float((fm_pad & ~ap_raw).sum()) / float(denom)
                safe_clip = float((fm_pad & ~ap_safe).sum()) / float(denom)
                if raw_clip > 0.002 or safe_clip > (0.015 if sh == "arch" else 0.025):
                    ok_focal = False
            ok_hero = True
            if ok_focal and clipped_hero_bboxes:
                nh_d = max(8, int(round(sh_ds * cand)))
                nw_d = max(8, int(round(sw_ds * cand)))
                oy_d = float((sh_ds - nh_d) // 2) / float(sh_ds)
                ox_d = float((sw_ds - nw_d) // 2) / float(sw_ds)
                sy_d = float(nh_d) / float(sh_ds)
                sx_d = float(nw_d) / float(sw_ds)
                for bb in clipped_hero_bboxes:
                    sbb = [
                        oy_d * 1000.0 + sy_d * float(bb[0]),
                        ox_d * 1000.0 + sx_d * float(bb[1]),
                        oy_d * 1000.0 + sy_d * float(bb[2]),
                        ox_d * 1000.0 + sx_d * float(bb[3]),
                    ]
                    if _bbox_clipped_fraction(sbb, sh, geom, inset_mm=0.0) > 0.01:
                        ok_hero = False
                        break
                    if sh in ("oval", "scalloped") and _bbox_clipped_fraction(sbb, sh, geom, inset_mm=breathing_mm) > 0.025:
                        ok_hero = False
                        break
            if ok_focal and ok_hero:
                chosen_scale = cand
                break
    else:
        chosen_scale = 0.88 if sh == "arch" else 0.86

    backdrop_rgb = _detect_backdrop_rgb(adapted_rgb[:, :, :3], plan_in)
    inset_rgb, affine = _scale_centered_with_replicate(
        adapted_rgb[:, :, :3],
        chosen_scale,
        top_center_bg_fill=bool(sh == "arch" and apex_triggered),
        border_rgb=backdrop_rgb,
    )
    updated_plan = dict(plan_in)
    if isinstance(updated_plan.get("focal_heroes"), list):
        updated_plan["focal_heroes"] = _transform_focal_heroes_bboxes(updated_plan["focal_heroes"], affine)
    if isinstance(updated_plan.get("raw_plan"), dict):
        raw_inner = dict(updated_plan["raw_plan"])
        if isinstance(raw_inner.get("focal_heroes"), list):
            raw_inner["focal_heroes"] = _transform_focal_heroes_bboxes(raw_inner["focal_heroes"], affine)
        updated_plan["raw_plan"] = raw_inner

    return inset_rgb, updated_plan, {
        "applied": True,
        "scale": round(float(chosen_scale), 3),
        "frame_shape": sh,
        "breathing_margin_pct": round(eff_breathing_frac * 100.0, 1),
        "max_spandrel_nonbg_pct": round(max_sp_frac * 100.0, 1),
        "max_hero_bbox_clip_pct": round(max_hero_clip * 100.0, 1),
        "trigger_reasons": reasons,
    }


def _quantize_adapted_rgb_to_locked_palette(
    img_rgb: np.ndarray,
    allowed_hexes: Sequence[str],
    *,
    is_diecut: bool = False,
) -> np.ndarray:
    """Strictly quantize adapted_rgb pixels to exact locked palette swatches (preserving #FFFFFF exterior on die-cuts)."""
    hex_list: List[str] = []
    seen_h: set[str] = set()
    for raw_h in allowed_hexes:
        try:
            nh = normalize_hex_color(str(raw_h))
        except ValueError:
            continue
        if nh not in seen_h:
            seen_h.add(nh)
            hex_list.append(nh)
    if not hex_list or img_rgb is None or img_rgb.ndim != 3 or img_rgb.shape[2] < 3:
        return img_rgb
    arr = np.asarray(img_rgb[:, :, :3], dtype=np.uint8)
    pal_rgb = np.array(
        [[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for h in hex_list],
        dtype=np.uint8,
    )
    pal_lab = cv2.cvtColor(pal_rgb.reshape(1, -1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
    lab_img = cv2.cvtColor(arr.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab).reshape(-1, 3)
    dists = np.linalg.norm(lab_img[:, None, :] - pal_lab[None, :, :], axis=2)
    lbl = np.argmin(dists, axis=1)
    quant = pal_rgb[lbl].reshape(arr.shape)
    if is_diecut:
        fg_m = _compute_diecut_fg_mask(arr)
        if not fg_m.all():
            quant = quant.copy()
            quant[~fg_m] = (255, 255, 255)
    return np.ascontiguousarray(quant, dtype=np.uint8)


def _align_focal_heroes_to_adapted_rgb(
    adapted_rgb: np.ndarray,
    plan_in: Dict[str, Any],
) -> Dict[str, Any]:
    """Snap clipped or slightly shifted focal_heroes bbox_1000 entries to realized adapted_rgb hero pixels."""
    if (
        adapted_rgb is None
        or adapted_rgb.ndim != 3
        or adapted_rgb.shape[2] < 3
        or not isinstance(plan_in, dict)
    ):
        return plan_in
    heroes = plan_in.get("focal_heroes")
    z_planes = plan_in.get("z_planes")
    if not isinstance(heroes, list) or not heroes or not isinstance(z_planes, list) or len(z_planes) < 2:
        return plan_in

    z_to_hex: Dict[int, str] = {}
    all_hexes: List[str] = []
    z_order: List[int] = []
    for zi, zp in enumerate(z_planes):
        if not isinstance(zp, dict):
            continue
        try:
            nh = normalize_hex_color(str(zp.get("swatch_hex") or ""))
        except ValueError:
            continue
        z_to_hex[int(zp.get("z_idx", zi))] = nh
        all_hexes.append(nh)
        z_order.append(int(zp.get("z_idx", zi)))
    if not all_hexes:
        return plan_in

    arr = np.asarray(adapted_rgb[:, :, :3], dtype=np.uint8)
    H, W = arr.shape[:2]
    if H < 32 or W < 32:
        return plan_in
    pal_rgb = np.array(
        [[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for h in all_hexes],
        dtype=np.uint8,
    )
    pal_lab = cv2.cvtColor(pal_rgb.reshape(1, -1, 3).astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0]
    img_lab = cv2.cvtColor(arr.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    flat_lab = img_lab.reshape(-1, 3)
    dists = np.linalg.norm(flat_lab[:, None, :] - pal_lab[None, :, :], axis=2)
    nearest_pos = np.argmin(dists, axis=1).reshape(H, W)
    nearest_de = dists[np.arange(flat_lab.shape[0]), nearest_pos.ravel()].reshape(H, W)

    # Other-hero centers to avoid jumping onto a different named hero of the same color
    other_centers: List[Tuple[int, float, float]] = []
    for hi, h in enumerate(heroes):
        bb = h.get("bbox_1000") if isinstance(h, dict) else None
        if isinstance(bb, (list, tuple)) and len(bb) == 4:
            other_centers.append((hi, 0.5 * (float(bb[1]) + float(bb[3])) * W / 1000.0, 0.5 * (float(bb[0]) + float(bb[2])) * H / 1000.0))

    snapped_heroes: List[Dict[str, Any]] = []
    any_changed = False
    for hi, fh in enumerate(heroes):
        if not isinstance(fh, dict):
            continue
        fc = dict(fh)
        bb = fc.get("bbox_1000")
        tz = fc.get("target_z_idx")
        if fc.get("is_backdrop") or not (isinstance(bb, (list, tuple)) and len(bb) == 4) or tz is None:
            snapped_heroes.append(fc)
            continue
        tz_i = int(tz)
        matching_pos = [pos for pos, z_val in enumerate(z_order) if z_val == tz_i]
        if not matching_pos:
            snapped_heroes.append(fc)
            continue
        pos_i = matching_pos[0]
        y0, x0, y1, x1 = (float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3]))
        py0 = max(0, min(H - 1, int(round(y0 * H / 1000.0))))
        px0 = max(0, min(W - 1, int(round(x0 * W / 1000.0))))
        py1 = max(py0 + 1, min(H, int(round(y1 * H / 1000.0))))
        px1 = max(px0 + 1, min(W, int(round(x1 * W / 1000.0))))
        bw_px = px1 - px0
        bh_px = py1 - py0

        tz_mask = (nearest_pos == pos_i) & (nearest_de <= 22.0)
        pad_y = min(int(round(0.11 * H)), max(28, int(round(0.75 * bh_px)) if bw_px > 2.2 * bh_px else int(round(0.11 * H))))
        pad_x = min(int(round(0.14 * W)), max(28, int(round(0.11 * W))))
        sy0, sy1 = max(0, py0 - pad_y), min(H, py1 + pad_y)
        sx0, sx1 = max(0, px0 - pad_x), min(W, px1 + pad_x)
        roi_m = tz_mask[sy0:sy1, sx0:sx1].astype(np.uint8)
        if int(roi_m.sum()) < 25:
            snapped_heroes.append(fc)
            continue

        n_cc, lab_cc, st_cc, ct_cc = cv2.connectedComponentsWithStats(roi_m, connectivity=8)
        plan_in_roi = np.zeros_like(roi_m, dtype=bool)
        plan_in_roi[py0 - sy0 : py1 - sy0, px0 - sx0 : px1 - sx0] = True
        plan_cx = 0.5 * (px0 + px1)
        plan_cy = 0.5 * (py0 + py1)

        is_wide_span = bw_px > 2.2 * bh_px
        sel_ccs: List[int] = []
        for c in range(1, n_cc):
            area_c = int(st_cc[c, cv2.CC_STAT_AREA])
            if area_c < 18:
                continue
            ov_c = int(((lab_cc == c) & plan_in_roi).sum())
            if ov_c < 10:
                continue
            # Do not pull in an adjacent hero CC centered closer to another declared hero than to this one
            # (skip for wide horizontal spanning elements like mantel_beam / holly_garland that run behind center accents).
            if not is_wide_span:
                ccx = sx0 + float(ct_cc[c][0])
                ccy = sy0 + float(ct_cc[c][1])
                d_self = ((ccx - plan_cx) ** 2 + (ccy - plan_cy) ** 2) ** 0.5
                closer_other = any(
                    (((ccx - ox) ** 2 + (ccy - oy) ** 2) ** 0.5) < 0.72 * d_self
                    for oi, ox, oy in other_centers
                    if oi != hi
                )
                if closer_other and ov_c < int(0.30 * area_c):
                    continue
            sel_ccs.append(c)

        if not sel_ccs:
            # Fallback for small shift where planned box fell just on a contrasting trim (e.g. cuff) next to body CC
            min_fb_area = max(35, int(round(0.20 * bw_px * bh_px)))
            best_c = None
            best_d = 1e9
            for c in range(1, n_cc):
                area_c = int(st_cc[c, cv2.CC_STAT_AREA])
                if area_c < min_fb_area:
                    continue
                ccx = sx0 + float(ct_cc[c][0])
                ccy = sy0 + float(ct_cc[c][1])
                d_self = ((ccx - plan_cx) ** 2 + (ccy - plan_cy) ** 2) ** 0.5
                if any((((ccx - ox) ** 2 + (ccy - oy) ** 2) ** 0.5) < 0.75 * d_self for oi, ox, oy in other_centers if oi != hi):
                    continue
                if d_self < best_d:
                    best_d = d_self
                    best_c = c
            if best_c is not None:
                sel_ccs.append(best_c)
            else:
                snapped_heroes.append(fc)
                continue

        union_m = np.isin(lab_cc, sel_ccs)
        tot_u = int(union_m.sum())
        ov_u = int((union_m & plan_in_roi).sum())
        orig_cov = float(ov_u) / float(max(1, tot_u))
        if ov_u >= 10 and orig_cov >= 0.85:
            snapped_heroes.append(fc)
            continue

        uys, uxs = np.nonzero(union_m)
        ny0 = max(0, int(round((sy0 + int(uys.min())) * 1000.0 / H)) - 4)
        nx0 = max(0, int(round((sx0 + int(uxs.min())) * 1000.0 / W)) - 4)
        ny1 = min(1000, int(round((sy0 + int(uys.max()) + 1) * 1000.0 / H)) + 4)
        nx1 = min(1000, int(round((sx0 + int(uxs.max()) + 1) * 1000.0 / W)) + 4)
        # Never collapse a wide spanning element (e.g. mantel_beam / garland) to a tiny sub-fragment
        if is_wide_span and (nx1 - nx0) < int(0.65 * (x1 - x0)):
            nx0 = min(int(round(x0)), nx0)
            nx1 = max(int(round(x1)), nx1)
            ny0 = min(int(round(y0)), ny0)
            ny1 = max(int(round(y1)), ny1)
        if (ny1 - ny0) >= 12 and (nx1 - nx0) >= 12 and ((ny1 - ny0) * (nx1 - nx0)) >= int(0.55 * (y1 - y0) * (x1 - x0)):
            fc["bbox_1000"] = [ny0, nx0, ny1, nx1]
            any_changed = True
        snapped_heroes.append(fc)

    if not any_changed:
        return plan_in
    out_plan = dict(plan_in)
    out_plan["focal_heroes"] = snapped_heroes
    if isinstance(out_plan.get("raw_plan"), dict):
        ri = dict(out_plan["raw_plan"])
        ri["focal_heroes"] = [dict(h) for h in snapped_heroes]
        out_plan["raw_plan"] = ri
    return out_plan


def adapt_scene(
    source_rgb: np.ndarray,
    spec: CraftSpec,
    api_key: Optional[str] = None,
    iterative_notes: str = "",
    progress_cb: Optional[Callable[[Dict[str, Any]], None]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Translate source artwork into an AdaptationPlan and swatch-locked, aspect-native adapted_rgb.

    Runs Gemini Vision + Image when ``api_key`` is supplied, and falls back deterministically
    offline when ``api_key`` is omitted or blank.
    """
    norm_spec = validate_and_normalize_spec(spec)
    n_interior = _compute_interior_layer_budget(norm_spec)
    eff_notes = (iterative_notes or "").strip() or (norm_spec.adaptation_notes or "").strip()
    eff_pen = bool(norm_spec.enable_pen_accents or prompt_requests_pen_accents(norm_spec.prompt, eff_notes))
    aspect_ratio = pick_gemini_aspect_ratio(norm_spec.w_mm, norm_spec.h_mm)
    is_framed_mode = norm_spec.mode in _FRAMED_MODES
    raw_fshape = str(norm_spec.frame_shape or "").strip().lower()
    active_frame_shape = raw_fshape if (is_framed_mode and raw_fshape in _ACTIVE_FRAME_SHAPES) else "none"
    frame_border_mm = _estimate_frame_border_mm(
        norm_spec.mode, norm_spec.w_mm, norm_spec.h_mm, active_frame_shape
    )
    eff_custom_text = (norm_spec.custom_text or "").strip() or None
    eff_include_eyelet = bool(
        getattr(norm_spec, "include_hanging_eyelet", False)
        or norm_spec.mode == "diecut_ornament"
    )

    if progress_cb is not None:
        try:
            progress_cb({
                "phase": "adapt_plan",
                "detail": f"Directing {n_interior}-plane cardstock adaptation ({norm_spec.adaptation_latitude})…",
            })
        except Exception:
            pass

    raw_plan = build_adaptation_plan(
        source_rgb,
        norm_spec.prompt,
        mode=norm_spec.mode,
        w_mm=norm_spec.w_mm,
        h_mm=norm_spec.h_mm,
        max_layers=n_interior,
        pack_theme=norm_spec.pack_theme,
        custom_palette=norm_spec.custom_palette,
        palette_locked=norm_spec.palette_locked,
        palette_finishes=norm_spec.palette_finishes,
        adaptation_latitude=norm_spec.adaptation_latitude,
        allow_multipiece_applique=norm_spec.allow_multipiece_applique,
        enable_pen_accents=eff_pen,
        iterative_notes=eff_notes,
        frame_shape=active_frame_shape,
        frame_border_mm=frame_border_mm,
        custom_text=eff_custom_text,
        include_hanging_eyelet=eff_include_eyelet,
        style_profile=getattr(norm_spec, "style_profile", "classic"),
        api_key=api_key,
    )

    if progress_cb is not None:
        try:
            progress_cb({
                "phase": "adapt_realize",
                "detail": f"Rendering flat-matte {aspect_ratio} swatch-locked artwork…",
            })
        except Exception:
            pass

    adapted_rgb, realize_meta = realize_adapted_artwork(
        source_rgb,
        raw_plan,
        w_mm=norm_spec.w_mm,
        h_mm=norm_spec.h_mm,
        mode=norm_spec.mode,
        frame_shape=active_frame_shape,
        frame_border_mm=frame_border_mm,
        custom_text=eff_custom_text,
        include_hanging_eyelet=eff_include_eyelet,
        palette_locked=norm_spec.palette_locked,
        palette_finishes=norm_spec.palette_finishes,
        style_profile=getattr(norm_spec, "style_profile", "classic"),
        api_key=api_key,
        iterative_notes=eff_notes,
    )
    adapted_rgb = np.ascontiguousarray(adapted_rgb[:, :, :3], dtype=np.uint8)
    realize_meta = dict(realize_meta or {})

    is_diecut_mode = norm_spec.mode in ("diecut_ornament", "diecut_cake_topper")
    is_online = bool(api_key and str(api_key).strip())
    z_planes_plan = raw_plan.get("z_planes") or []
    locked_hexes = (
        list(norm_spec.custom_palette)
        if (norm_spec.palette_locked and norm_spec.custom_palette)
        else ([p.get("swatch_hex") for p in z_planes_plan if isinstance(p, dict) and p.get("swatch_hex")] if norm_spec.palette_locked else [])
    )
    if norm_spec.palette_locked and locked_hexes:
        adapted_rgb = _quantize_adapted_rgb_to_locked_palette(
            adapted_rgb, locked_hexes, is_diecut=is_diecut_mode
        )
    fg_mask_1 = _compute_diecut_fg_mask(adapted_rgb) if is_diecut_mode else None
    purity_12_pct = _compute_swatch_purity_pct(
        adapted_rgb,
        z_planes_plan,
        max_de=FLATNESS_PURITY_MAX_DE,
        fg_mask=fg_mask_1,
    )
    purity_6_pct = _compute_swatch_purity_pct(
        adapted_rgb,
        z_planes_plan,
        max_de=FLATNESS_PURITY_STRICT_DE,
        fg_mask=fg_mask_1,
    )
    realize_meta["swatch_pure_12de_pct"] = purity_12_pct
    realize_meta["swatch_pure_6de_pct"] = purity_6_pct
    realize_meta["flatness_retry_triggered"] = False

    needs_flat_retry = (
        purity_12_pct < FLATNESS_PURITY_MIN_PCT or purity_6_pct < FLATNESS_PURITY_6DE_MIN_PCT
    )
    if is_online and z_planes_plan and needs_flat_retry:
        realize_meta["flatness_retry_triggered"] = True
        realize_meta["flatness_retry_initial_pct"] = purity_12_pct
        realize_meta["flatness_retry_initial_6de_pct"] = purity_6_pct
        realize_meta["flatness_retry_count"] = 0
        realize_meta["flatness_retry_sourceless_triggered"] = False
        best_p12 = purity_12_pct
        best_p6 = purity_6_pct
        any_accepted = False
        can_drop_source = (
            norm_spec.mode != "photo_shadowbox"
            and norm_spec.adaptation_latitude != "faithful"
        )
        retry_attempts = [
            (
                source_rgb,
                False,
                (
                    f"CRITICAL: previous render was painterly/shaded (only {best_p6:.1f}% within 6 dE and "
                    f"{best_p12:.1f}% within 12 dE of exact cardstock swatches). "
                    "Re-render strictly as 100% FLAT UNSHADED solid-color matte cardstock paper cutouts using ONLY "
                    "the exact hex swatches with zero gradients, zero drop shadows, zero airbrushing, and crisp hard vector edges!"
                ),
            ),
        ]
        for attempt_idx, (ref_img, is_sourceless, flat_directive) in enumerate(retry_attempts, start=1):
            if progress_cb is not None:
                try:
                    progress_cb({
                        "phase": "adapt_realize",
                        "detail": (
                            f"Retrying strictly flat-matte render #{attempt_idx} (swatch purity "
                            f"{best_p12:.1f}% @12dE / {best_p6:.1f}% @6dE)…"
                        ),
                    })
                except Exception:
                    pass
            retry_notes = f"{eff_notes} | {flat_directive}" if eff_notes else flat_directive
            try:
                retry_rgb, retry_meta = realize_adapted_artwork(
                    ref_img,
                    raw_plan,
                    w_mm=norm_spec.w_mm,
                    h_mm=norm_spec.h_mm,
                    mode=norm_spec.mode,
                    frame_shape=active_frame_shape,
                    frame_border_mm=frame_border_mm,
                    custom_text=eff_custom_text,
                    include_hanging_eyelet=eff_include_eyelet,
                    palette_locked=norm_spec.palette_locked,
                    palette_finishes=norm_spec.palette_finishes,
                    style_profile=getattr(norm_spec, "style_profile", "classic"),
                    api_key=api_key,
                    iterative_notes=retry_notes,
                )
                retry_rgb = np.ascontiguousarray(retry_rgb[:, :, :3], dtype=np.uint8)
                if norm_spec.palette_locked and locked_hexes:
                    retry_rgb = _quantize_adapted_rgb_to_locked_palette(
                        retry_rgb, locked_hexes, is_diecut=is_diecut_mode
                    )
                fg_mask_r = _compute_diecut_fg_mask(retry_rgb) if is_diecut_mode else None
                retry_purity_12_pct = _compute_swatch_purity_pct(
                    retry_rgb,
                    z_planes_plan,
                    max_de=FLATNESS_PURITY_MAX_DE,
                    fg_mask=fg_mask_r,
                )
                retry_purity_6_pct = _compute_swatch_purity_pct(
                    retry_rgb,
                    z_planes_plan,
                    max_de=FLATNESS_PURITY_STRICT_DE,
                    fg_mask=fg_mask_r,
                )
                realize_meta["flatness_retry_count"] = attempt_idx
                if is_sourceless:
                    realize_meta["flatness_retry_sourceless_triggered"] = True
                accepted = _is_better_swatch_purity(
                    retry_purity_12_pct, retry_purity_6_pct, best_p12, best_p6
                )
                if accepted:
                    adapted_rgb = retry_rgb
                    best_p12 = retry_purity_12_pct
                    best_p6 = retry_purity_6_pct
                    any_accepted = True
                    prev_count = int(realize_meta.get("flatness_retry_count", attempt_idx))
                    prev_sourceless = bool(realize_meta.get("flatness_retry_sourceless_triggered", False))
                    realize_meta = dict(retry_meta or {})
                    realize_meta["swatch_pure_12de_pct"] = best_p12
                    realize_meta["swatch_pure_6de_pct"] = best_p6
                    realize_meta["flatness_retry_triggered"] = True
                    realize_meta["flatness_retry_initial_pct"] = purity_12_pct
                    realize_meta["flatness_retry_initial_6de_pct"] = purity_6_pct
                    realize_meta["flatness_retry_count"] = prev_count
                    realize_meta["flatness_retry_sourceless_triggered"] = prev_sourceless
                realize_meta["flatness_retry_candidate_pct"] = retry_purity_12_pct
                realize_meta["flatness_retry_candidate_6de_pct"] = retry_purity_6_pct
                realize_meta["flatness_retry_accepted"] = any_accepted
            except Exception:
                realize_meta["flatness_retry_accepted"] = any_accepted

            # If attempt #1 stayed severely painterly/off-palette (e.g. dark alley shading copied from source_rgb),
            # run one clean sourceless swatch-locked pass purely from AdaptationPlan to break painterly color drift!
            if (
                attempt_idx == 1
                and can_drop_source
                and (best_p12 < FLATNESS_SEVERE_12DE_PCT or best_p6 < FLATNESS_SEVERE_6DE_PCT)
            ):
                retry_attempts.append((
                    None,
                    True,
                    (
                        f"CRITICAL SOURCELESS FLAT-SWATCH RESCUE: prior renders stayed severely off-palette "
                        f"({best_p6:.1f}% @6dE / {best_p12:.1f}% @12dE). Synthesize strictly from the z_planes "
                        "cardstock plan as 100% FLAT SILKSCREEN VECTOR CUTOUTS using ONLY the exact listed hex "
                        "swatches—ZERO extra hues, ZERO shading/lighting gradients, ZERO painterly clutter, "
                        "and razor-sharp solid paper-cut silhouettes!"
                    ),
                ))

    if active_frame_shape in ("arch", "oval", "scalloped"):
        adapted_rgb, raw_plan, inset_info = _apply_aperture_safe_inset_if_clipped(
            adapted_rgb,
            raw_plan,
            frame_shape=active_frame_shape,
            frame_border_mm=frame_border_mm,
            w_mm=norm_spec.w_mm,
            h_mm=norm_spec.h_mm,
        )
        realize_meta["aperture_safe_inset"] = inset_info
        realize_meta["aperture_safe_inset_applied"] = bool(inset_info.get("applied"))
        realize_meta["aperture_safe_inset_scale"] = float(inset_info.get("scale", 1.0))
        if norm_spec.palette_locked and locked_hexes:
            adapted_rgb = _quantize_adapted_rgb_to_locked_palette(
                adapted_rgb, locked_hexes, is_diecut=is_diecut_mode
            )
        if inset_info.get("applied") and z_planes_plan:
            realize_meta["swatch_pure_12de_pct"] = _compute_swatch_purity_pct(
                adapted_rgb, z_planes_plan, max_de=FLATNESS_PURITY_MAX_DE
            )
            realize_meta["swatch_pure_6de_pct"] = _compute_swatch_purity_pct(
                adapted_rgb, z_planes_plan, max_de=FLATNESS_PURITY_STRICT_DE
            )

    raw_plan = _align_focal_heroes_to_adapted_rgb(adapted_rgb, raw_plan)

    used_gemini = bool(
        str(raw_plan.get("engine_used", "")).startswith("gemini")
        or str(realize_meta.get("engine_used", "")).startswith("gemini")
    )
    enriched_raw = dict(raw_plan)
    enriched_raw["aspect_ratio"] = aspect_ratio
    enriched_raw["realization_metrics"] = dict(realize_meta)
    if eff_notes:
        enriched_raw["iterative_notes"] = eff_notes

    eff_style_profile = str(
        raw_plan.get("style_profile") or getattr(norm_spec, "style_profile", "classic") or "classic"
    ).strip().lower()
    merged_finishes = dict(norm_spec.palette_finishes or {})
    for _zp in (enriched_raw.get("z_planes") or []):
        if isinstance(_zp, dict) and _zp.get("swatch_hex") and _zp.get("paper_finish"):
            _hx = str(_zp["swatch_hex"]).strip().upper()
            merged_finishes.setdefault(_hx, str(_zp["paper_finish"]).strip().lower())
    enriched_raw["style_profile"] = eff_style_profile

    dto = AdaptationPlan.from_dict({
        "raw_plan": enriched_raw,
        "aspect_ratio": aspect_ratio,
        "used_gemini": used_gemini,
        "iterative_notes": eff_notes,
    })

    # Merge canonical DTO keys with Director z_planes/mood keys so both UI/contracts and Realizer consume one clean dict
    plan_dict = dto.to_dict()
    plan_dict.update({
        "mode": enriched_raw.get("mode", norm_spec.mode),
        "style_profile": eff_style_profile,
        "mood": enriched_raw.get("mood", ""),
        "story_essence": enriched_raw.get("story_essence", dto.subject_essence),
        "focal_subjects": list(enriched_raw.get("focal_subjects") or []),
        "focal_heroes": [dict(h) for h in (enriched_raw.get("focal_heroes") or []) if isinstance(h, dict)],
        "z_planes": [dict(p) for p in (enriched_raw.get("z_planes") or [])],
        "composition_moves": list(enriched_raw.get("composition_moves") or []),
        "frame_recommendation": dict(enriched_raw.get("frame_recommendation") or {}),
        "active_frame_shape": enriched_raw.get("active_frame_shape", active_frame_shape),
        "frame_border_mm": float(enriched_raw.get("frame_border_mm", frame_border_mm) or 0.0),
        "has_custom_text": bool(enriched_raw.get("has_custom_text", eff_custom_text is not None)),
        "include_hanging_eyelet": bool(enriched_raw.get("include_hanging_eyelet", eff_include_eyelet)),
        "rationale": enriched_raw.get("rationale", dto.composition_strategy),
        "engine_used": enriched_raw.get("engine_used", "deterministic_fallback"),
        "palette_locked": bool(norm_spec.palette_locked),
        "palette_finishes": merged_finishes,
        "realization_metrics": dict(realize_meta),
    })
    if enriched_raw.get("aperture_clipping_warning"):
        plan_dict["aperture_clipping_warning"] = str(enriched_raw["aperture_clipping_warning"])
    if isinstance(enriched_raw.get("aperture_clipping_guard"), dict):
        plan_dict["aperture_clipping_guard"] = dict(enriched_raw["aperture_clipping_guard"])
    return adapted_rgb, plan_dict


def critique_and_mutate_swarm(
    spec: CraftSpec,
    round_idx: int,
    masks: Any,
    colors: Any,
    bondings: Any,
    pen_draw_paths: Any,
    multipiece_indices: Any,
    foam_adv: Dict[str, Any],
    stack_adv: Dict[str, Any],
    cut_adv: Dict[str, Any],
    *,
    preview_png: Any = None,
    contact_sheet_png: Any = None,
    ppm: float = 5.0,
    w_mm: float = 127.0,
    h_mm: float = 177.8,
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
    protect_top_layers: int = 0,
) -> Dict[str, Any]:
    """Run sliding-scale (1..4) LLM swarm personas + Director surgical mutations."""
    return run_swarm_round(
        spec=spec,
        round_idx=round_idx,
        masks=masks,
        colors=colors,
        bondings=bondings,
        pen_draw_paths=pen_draw_paths,
        multipiece_indices=multipiece_indices,
        foam_adv=foam_adv,
        stack_adv=stack_adv,
        cut_adv=cut_adv,
        preview_png=preview_png,
        contact_sheet_png=contact_sheet_png,
        ppm=ppm,
        w_mm=w_mm,
        h_mm=h_mm,
        api_key=api_key,
        transport=transport,
        protect_top_layers=protect_top_layers,
    )


def render_contact_sheet(
    masks: Any,
    colors: Any,
    bondings: Any,
    out_path: Any,
    *,
    layer_names: Any = None,
    pen_draw_paths: Any = None,
    multipiece_indices: Any = None,
) -> Any:
    """Render per-layer cardstock contact sheet PNG for VLM critique & UI inspection."""
    return render_layer_contact_sheet(
        masks,
        colors,
        bondings,
        out_path,
        layer_names=layer_names,
        pen_draw_paths=pen_draw_paths,
        multipiece_indices=multipiece_indices,
    )


def _compute_diecut_fg_mask(img_rgb: np.ndarray) -> np.ndarray:
    """Return foreground mask excluding border-connected pure-white canvas background (L* >= 97.5, chroma <= 3.2)."""
    arr = np.asarray(img_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        return np.ones(arr.shape[:2], dtype=bool)
    rgb = arr[:, :, :3]
    if rgb.dtype == np.uint8:
        rgb_f = rgb.astype(np.float32) / 255.0
    else:
        f = np.nan_to_num(rgb.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
        if f.size > 0 and float(f.max()) > 1.0:
            f = f / 255.0
        rgb_f = np.clip(f, 0.0, 1.0)
    h, w = rgb_f.shape[:2]
    lab = cv2.cvtColor(rgb_f, cv2.COLOR_RGB2Lab)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    near_white = (lab[:, :, 0] >= 97.5) & (chroma <= 3.2)
    if not near_white.any():
        return np.ones((h, w), dtype=bool)
    n_cc, lbls = cv2.connectedComponents(near_white.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return np.ones((h, w), dtype=bool)
    corner_labels = {
        int(lbls[0, 0]),
        int(lbls[0, w - 1]),
        int(lbls[h - 1, 0]),
        int(lbls[h - 1, w - 1]),
    }
    corner_labels.discard(0)
    if not corner_labels:
        return np.ones((h, w), dtype=bool)
    border_labels = (
        set(np.unique(lbls[0, :]).tolist())
        | set(np.unique(lbls[-1, :]).tolist())
        | set(np.unique(lbls[:, 0]).tolist())
        | set(np.unique(lbls[:, -1]).tolist())
    )
    border_labels.discard(0)
    bg = np.isin(lbls, list(border_labels))
    bg_frac = float(bg.mean())
    if 0.03 <= bg_frac <= 0.97:
        return ~bg
    return np.ones((h, w), dtype=bool)


def peel_scene(
    adapted_rgb: np.ndarray,
    adaptation_plan: Dict[str, Any],
    *,
    mode: str = "shadowbox_framed",
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
) -> Dict[str, Any]:
    """Run LayerPeeler semantic object peeling on adapted_rgb to obtain depth-coherent Z-map and focal hero masks."""
    is_framed = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
    fg_mask = None if is_framed else _compute_diecut_fg_mask(adapted_rgb)
    return peel_semantic_depth_map(
        adapted_rgb,
        adaptation_plan,
        api_key=api_key,
        transport=transport,
        is_framed=is_framed,
        fg_mask=fg_mask,
    )


def probe_gemini_capabilities(api_key: Optional[str] = None, transport: Optional[Any] = None) -> Dict[str, Any]:
    """Detect memoized Gemini text/vision/image/omni capabilities via /v1beta/models."""
    return detect_gemini_capabilities(api_key, transport=transport)
