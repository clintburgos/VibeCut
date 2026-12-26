"""Semantic Plane Realizer for Book-to-Movie layered physical cardstock stacks.

Converts a flat, swatch-constrained adapted RGB artwork and its AdaptationPlan
into cuttable layered masks with exact topology guarantees:
  - Default (allow_multipiece_applique=False): strictly 1 connected piece per
    sheet via cumulative stacked-window holes + MST-chained structural bridges.
  - Opt-in (allow_multipiece_applique=True): preserves intentional flat-glued
    multi-piece applique components (FLAT_GLUE) with Assembly Blueprint metadata.
"""
from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.spatial import cKDTree

from contracts import JOY_XTRA_FINE_PEN_WIDTH_PT, PLACEMENT_GUIDE_HEX, snap_to_joy_xtra_pen_hex
from .cardstock_r13_core import _zhang_suen_thinning, rgb_to_true_lab
from .layered_text_welder_v2 import extract_placement_guide_polylines
from .object_native_amodal import (
    apply_object_native_amodal,
    is_object_native_mode_enabled,
    remap_layer_metadata_and_assemblies,
    resolve_support_layer_indices,
)
from .semantic_layer_peeler import (
    extract_luminous_z0_openings,
    peel_semantic_depth_map,
    sanitize_peeler_z_map_for_plan,
    select_hero_aware_cc,
)

_FRAMED_MODES = frozenset({"shadowbox_framed", "photo_shadowbox", "led_lightbox"})
_HEX_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_LANDFORM_OR_BG_ROLE_RE = re.compile(
    r"(?:^|[_\W])("
    r"landform|landscape|mesa|mesas|butte|buttes|mountain|mountains|peak|peaks|"
    r"hill|hills|ridge|ridges|canyon|canyons|cliff|cliffs|valley|valleys|"
    r"horizon|sky|skies|cloud|clouds|water|ocean|sea|river|lake|pond|waves?|"
    r"backdrop|background|terrain|ground|meadow|forest|headland|headlands|pavement|"
    r"snow|snowbank|snowbanks|snowdrift|snowdrifts|terrace|terraces|ice|frost|bank|banks|shore|stream|brook"
    r")(?:$|[_\W])",
    re.IGNORECASE,
)
_MIN_NOISE_AREA_MM2 = 2.5
_MIN_BRIDGE_WIDTH_MM = 2.2
_MAX_FRAME_SKY_BRIDGE_MM = 8.0
_MIN_APPLIQUE_AREA_MM2 = 12.0
_MIN_APPLIQUE_WIDTH_MM = 2.0
_MAX_APPLIQUE_PIECES = 8
_STD_MAT_AREA_MM2 = 22580.6  # 5x7 in (127.0 x 177.8 mm)
_NON_HERO_APPLIQUE_FLOOR_MM2 = 65.0
_MIN_COMPACT_NON_HERO_FLOOR_MM2 = 25.0
_CROSS_HERO_STRAY_MAX_MM2 = 45.0
_HERO_APPLIQUE_FLOOR_MM2 = 18.0
_APPLIQUE_BLADE_OPEN_R_MM = 0.6
_HERO_APPLIQUE_BLADE_OPEN_R_MM = 0.38
_BEZEL_FRAMING_MIN_AREA_MM2 = 180.0
_BEZEL_FRAMING_MIN_SHARE = 0.15
_MIN_CENTERED_HERO_AREA_MM2 = 350.0
_MIN_CENTERED_HERO_WIDTH_MM = 10.0
_MIN_EXPLICIT_CENTERED_HERO_AREA_MM2 = 180.0
_MIN_EXPLICIT_CENTERED_HERO_WIDTH_MM = 4.5
_MIN_OCCLUDED_HERO_PART_MM2 = 12.0
_MIN_NON_GLOW_PINHOLE_MM2 = 2.5
_MAX_NON_GLOW_SLIT_WIDTH_MM = 1.2
_MAX_HERO_OVERLAP_SLIT_MM = 2.5
_MAX_CENTERED_HERO_SHEETS = 2
_MIN_VISIBLE_SHEET_MM2 = 0.5
_MAX_PROMOTE_DE = 22.0
_K3 = np.ones((3, 3), dtype=np.uint8)


def _normalize_hex(raw: Any) -> str:
    """Validate and return canonical uppercase '#RRGGBB' hex string."""
    m = _HEX_RE.match(str(raw or "").strip())
    if not m:
        raise ValueError(f"Invalid hex color in AdaptationPlan: {raw!r}")
    return f"#{m.group(1).upper()}"


def _hex_to_lab(hx: str) -> np.ndarray:
    h = hx.lstrip("#")
    rgb = np.array([[[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]]], dtype=np.uint8)
    return rgb_to_true_lab(rgb)[0, 0].astype(np.float32)


def _to_uint8_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Normalize an HxWx3+ numpy image (uint8, float [0,1], or float [0,255]) into contiguous uint8 RGB."""
    arr = np.asarray(img_rgb)
    if arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("adapted_rgb must be an HxWx3 RGB numpy array.")
    rgb = arr[:, :, :3]
    if rgb.dtype == np.uint8:
        return np.ascontiguousarray(rgb)
    f = rgb.astype(np.float32)
    if f.size > 0 and float(np.nanmax(f)) <= 1.0 and float(np.nanmin(f)) >= 0.0:
        f = f * 255.0
    f = np.nan_to_num(f, nan=0.0, posinf=255.0, neginf=0.0)
    return np.ascontiguousarray(np.clip(np.round(f), 0.0, 255.0).astype(np.uint8))


def _fit_cover_rgb(img_rgb: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """Cover-crop and resize uint8 RGB cleanly to exact (target_h, target_w) without stretching."""
    ih, iw = img_rgb.shape[:2]
    if iw == target_w and ih == target_h:
        return img_rgb.copy()
    target_ar = float(target_w) / float(max(target_h, 1))
    src_ar = float(iw) / float(max(ih, 1))
    if src_ar > target_ar * 1.005:
        crop_w = max(8, int(round(ih * target_ar)))
        ox = max(0, (iw - crop_w) // 2)
        cropped = img_rgb[:, ox:ox + crop_w]
    elif src_ar < target_ar / 1.005:
        crop_h = max(8, int(round(iw / target_ar)))
        oy = max(0, (ih - crop_h) // 2)
        cropped = img_rgb[oy:oy + crop_h, :]
    else:
        cropped = img_rgb
    interp = cv2.INTER_AREA if (cropped.shape[1] >= target_w and cropped.shape[0] >= target_h) else cv2.INTER_LINEAR
    return cv2.resize(cropped, (target_w, target_h), interpolation=interp)


def _max_inscribed_width_mm(mask_bool: np.ndarray, ppm: float) -> float:
    """Return max inscribed diameter (2 * max EDT) of a binary mask in millimeters."""
    if not mask_bool.any():
        return 0.0
    dt = cv2.distanceTransform(mask_bool.astype(np.uint8), cv2.DIST_L2, 5)
    return float(2.0 * dt.max() / max(ppm, 1e-6))


def _detect_diecut_subject_mask(interior_rgb: np.ndarray, ppm: float = 5.0) -> np.ndarray:
    """Exclude border-connected pure-white canvas and >=35 mm^2 enclosed #FFFFFF sky pockets on die-cut crafts."""
    h, w = interior_rgb.shape[:2]
    lab = rgb_to_true_lab(interior_rgb).astype(np.float32)
    chroma = np.hypot(lab[:, :, 1], lab[:, :, 2])
    white_ext = (lab[:, :, 0] >= 97.5) & (chroma <= 3.2)
    if not white_ext.any():
        return np.ones((h, w), dtype=bool)
    n_cc, lbls = cv2.connectedComponents(white_ext.astype(np.uint8), connectivity=4)
    if n_cc <= 1:
        return np.ones((h, w), dtype=bool)
    border_labels = (
        set(np.unique(lbls[0, :]).tolist())
        | set(np.unique(lbls[-1, :]).tolist())
        | set(np.unique(lbls[:, 0]).tolist())
        | set(np.unique(lbls[:, -1]).tolist())
    )
    border_labels.discard(0)
    if not border_labels:
        return np.ones((h, w), dtype=bool)
    bg = np.isin(lbls, list(border_labels))
    bg_frac = float(bg.mean())
    if not (0.05 <= bg_frac <= 0.97):
        return np.ones((h, w), dtype=bool)
    fg = ~bg
    # Also preserve enclosed pure-white #FFFFFF sky pockets (L*>=97, C<=3.5, >=35 mm^2) as intentional negative cutouts!
    white_pocket = (lab[:, :, 0] >= 97.0) & (chroma <= 3.5) & fg
    if white_pocket.any():
        p2 = max(float(ppm) * float(ppm), 1e-6)
        min_pocket_px = max(25, int(round(35.0 * p2)))
        n_wp, wlbl, wst, _ = cv2.connectedComponentsWithStats(white_pocket.astype(np.uint8), connectivity=8)
        for cid in range(1, n_wp):
            if int(wst[cid, cv2.CC_STAT_AREA]) >= min_pocket_px:
                fg[wlbl == cid] = False
    return fg


def _detect_thin_dark_strokes(interior_rgb: np.ndarray, ppm: float) -> np.ndarray:
    """Detect thin (<= 1.45 mm) dark interior line strokes via morphological black-hat."""
    gray = cv2.cvtColor(interior_rgb, cv2.COLOR_RGB2GRAY)
    bh_k = max(5, int(round(1.6 * ppm)) | 1)
    k_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bh_k, bh_k))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, k_bh)
    raw = (blackhat >= 42) & (gray <= 110)
    if not raw.any():
        return raw
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(raw.astype(np.uint8), connectivity=8)
    min_px = max(6, int(round(1.5 * ppm)))
    thin = np.zeros_like(raw, dtype=bool)
    for cid in range(1, n_cc):
        if int(stats[cid, cv2.CC_STAT_AREA]) < min_px:
            continue
        comp = lbls == cid
        if _max_inscribed_width_mm(comp, ppm) <= 1.45:
            thin |= comp
    return thin


def _snap_to_depth_map(
    interior_rgb: np.ndarray,
    pal_lab: np.ndarray,
    ppm: float,
    thin_strokes: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """Snap interior RGB pixels in CIE Lab to exact z_planes with fringe cleanup and pen-stroke healing."""
    h, w = interior_rgb.shape[:2]
    lab_raw = rgb_to_true_lab(interior_rgb).astype(np.float32)
    dists_raw = np.linalg.norm(lab_raw[:, :, None, :] - pal_lab[None, None, :, :], axis=3)
    min_d_raw = dists_raw.min(axis=2)
    mean_snap_de = float(min_d_raw.mean())
    z_map = np.argmin(dists_raw, axis=2).astype(np.int32)

    fringe = (min_d_raw > 5.0) & (~thin_strokes)
    if float(fringe.mean()) > 0.004:
        bgr = cv2.cvtColor(interior_rgb, cv2.COLOR_RGB2BGR)
        smooth_rgb = cv2.cvtColor(cv2.bilateralFilter(bgr, d=5, sigmaColor=18, sigmaSpace=3), cv2.COLOR_BGR2RGB)
        lab_sm = rgb_to_true_lab(smooth_rgb).astype(np.float32)
        z_sm = np.argmin(np.linalg.norm(lab_sm[:, :, None, :] - pal_lab[None, None, :, :], axis=3), axis=2).astype(np.int32)
        z_map = np.where(fringe, z_sm, z_map)
        z_med = cv2.medianBlur(z_map.astype(np.uint8), 3).astype(np.int32)
        z_map = np.where(fringe, z_med, z_map)

    if thin_strokes.any():
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        n_cc, lbls, _, _ = cv2.connectedComponentsWithStats(thin_strokes.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            comp = lbls == cid
            ring = (cv2.dilate(comp.astype(np.uint8), k_ring) > 0) & (~comp) & (~thin_strokes)
            if not ring.any():
                continue
            ring_vals, counts = np.unique(z_map[ring], return_counts=True)
            best_i = int(np.argmax(counts))
            dom_z = int(ring_vals[best_i])
            if float(counts[best_i]) / float(counts.sum()) >= 0.75 and float(pal_lab[dom_z, 0]) >= 32.0:
                z_map[comp] = dom_z

    speck_px = max(3, int(round(0.35 * ppm * ppm)))
    speck_mask = np.zeros((h, w), dtype=bool)
    for k in range(len(pal_lab)):
        mk = (z_map == k).astype(np.uint8)
        if not mk.any():
            continue
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
        for cid in range(1, n_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) < speck_px:
                speck_mask |= (lbls == cid)

    if speck_mask.any() and (~speck_mask).any():
        _, nearest = distance_transform_edt(speck_mask, return_indices=True)
        z_map = np.where(speck_mask, z_map[nearest[0], nearest[1]], z_map)
    return z_map, mean_snap_de


def _heal_spurious_z0_shadows(
    z_map: np.ndarray,
    dists_raw: np.ndarray,
    ppm: float,
) -> np.ndarray:
    """Reassign enclosed high-Delta-E shadow/midtone patches wrongly snapped to z=0 onto their bordering foreground plane.

    Real z=0 luminous elements (sky, glowing windows, moon, lantern beam, bright reflections) match pal_lab[0] closely
    (typically Delta-E <= 11), whereas cast drop-shadows or tan wood highlights inside foreground objects often win
    naive Lab argmin at Delta-E >= 16-35 and punch ragged holes all the way through L01..L_top to the backing sheet.
    """
    z0_mask = z_map == 0
    if not z0_mask.any():
        return z_map
    d0_all = dists_raw[:, :, 0]
    z0_ref = float(np.percentile(d0_all[z0_mask], 25))
    spurious_thr = max(16.0, z0_ref + 8.0)

    out = z_map.copy()
    h, w = z_map.shape
    max_patch_px = int(round(200.0 * max(float(ppm), 1e-6) ** 2))
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(z0_mask.astype(np.uint8), connectivity=8)
    for cid in range(1, n_cc):
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        if area_px < 4 or area_px > max_patch_px:
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        # Never touch open border-connected sky/horizon regions.
        if x0 == 0 or y0 == 0 or (x0 + bw) >= w or (y0 + bh) >= h:
            continue
        comp = lbls == cid
        if float(np.median(d0_all[comp])) < spurious_thr:
            continue
        ring = (cv2.dilate(comp.astype(np.uint8), _K3) > 0) & (~comp) & (out > 0)
        if not ring.any():
            continue
        vals, cnts = np.unique(out[ring], return_counts=True)
        total_r = float(cnts.sum())
        order = np.argsort(-cnts)
        top_z = int(vals[order[0]])
        top_share = float(cnts[order[0]]) / max(total_r, 1.0)
        if top_share >= 0.45:
            target_z = top_z
        else:
            # Among substantial bordering planes (>= 20% border), pick the closest Lab match to comp.
            cands = [int(vals[idx]) for idx in order if float(cnts[idx]) / max(total_r, 1.0) >= 0.20] or [top_z]
            target_z = min(cands, key=lambda kz: float(np.median(dists_raw[:, :, kz][comp])))
        out[comp] = target_z
    return out


def _is_centered_foam_hero_candidate(
    z_map: np.ndarray,
    k: int,
    anchor_mode: str,
    ppm: float,
    *,
    glow_protect_mask: Optional[np.ndarray] = None,
    role: str = "",
) -> bool:
    """Detect a sturdy center-stage hero suitable for bridge-free mounting without outer frame tethers."""
    am = str(anchor_mode or "").strip().lower()
    if k == 0 or am in ("base_full", "backed_window", "multipiece_applique", "frame_anchored"):
        return False
    mk = z_map == k
    if not mk.any():
        return False
    area_frac = float(mk.mean())
    if area_frac >= 0.50:
        return False
    is_explicit = am == "centered_foam_hero"
    if not is_explicit:
        if role and _LANDFORM_OR_BG_ROLE_RE.search(role):
            return False
        xs_mk = np.where(mk)[1]
        mk_span_w = float(int(xs_mk.max()) - int(xs_mk.min()) + 1) / float(max(z_map.shape[1], 1))
        if mk_span_w >= 0.65:
            return False
    # For explicit centered_foam_hero planes, unify fragments split by a front crossing layer (z > k) before
    # evaluating main hero body size/width, and ignore disconnected stray edge shadows of the same swatch.
    eval_mk = mk
    if is_explicit:
        upper_k = z_map > k
        if upper_k.any():
            r_cr = max(2, int(round(3.0 * float(ppm))))
            k_cr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cr + 1, 2 * r_cr + 1))
            crossed = (cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_CLOSE, k_cr) > 0) & upper_k
            if crossed.any():
                eval_mk = mk | crossed
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(eval_mk.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return False
    best_cid = 1 + int(np.argmax([int(stats[c, cv2.CC_STAT_AREA]) for c in range(1, n_cc)]))
    main_comp = lbls == best_cid
    edge_check_m = main_comp if is_explicit else mk
    edges_touched = (
        int(edge_check_m[0, :].any())
        + int(edge_check_m[-1, :].any())
        + int(edge_check_m[:, 0].any())
        + int(edge_check_m[:, -1].any())
    )
    if (not is_explicit) and edges_touched > 0:
        return False
    if is_explicit and edges_touched >= 2:
        return False
    main_area_mm2 = float(stats[best_cid, cv2.CC_STAT_AREA]) / max(ppm * ppm, 1e-6)
    min_area = _MIN_EXPLICIT_CENTERED_HERO_AREA_MM2 if is_explicit else _MIN_CENTERED_HERO_AREA_MM2
    if main_area_mm2 < min_area:
        return False
    width_eval = main_comp
    if is_explicit:
        # Close narrow non-glow internal shading cutouts (<= 2.5 mm) so slender deck/detail slots inside a sturdy
        # hull/body never falsely reject an explicitly planned centered_foam_hero!
        width_eval = _close_micro_pinholes(
            main_comp,
            ppm,
            glow_protect_mask=glow_protect_mask,
            non_glow_pinhole_mm2=15.0,
            non_glow_slit_width_mm=2.5,
        )
    min_w = _MIN_EXPLICIT_CENTERED_HERO_WIDTH_MM if is_explicit else _MIN_CENTERED_HERO_WIDTH_MM
    return _max_inscribed_width_mm(width_eval, ppm) >= min_w


def _touches_any_edge(mask_bool: np.ndarray, pad_px: int = 0, margin_px: int = 0) -> bool:
    """Return True if mask_bool has active pixels touching the outer (or interior pad_px+margin_px) boundary."""
    h, w = mask_bool.shape[:2]
    b = max(0, int(pad_px)) + max(0, int(margin_px))
    if b <= 0:
        return bool(
            mask_bool[0, :].any()
            or mask_bool[-1, :].any()
            or mask_bool[:, 0].any()
            or mask_bool[:, -1].any()
        )
    if 2 * b >= h or 2 * b >= w:
        return bool(mask_bool.any())
    return bool(
        mask_bool[:b + 1, :].any()
        or mask_bool[h - 1 - b:, :].any()
        or mask_bool[:, :b + 1].any()
        or mask_bool[:, w - 1 - b:].any()
    )


def _filter_centered_hero_boxes(
    boxes: Optional[Sequence[Tuple[int, int, int, int]]],
    full_h: int,
    full_w: int,
    pad_px: int,
) -> Optional[List[Tuple[int, int, int, int]]]:
    """Filter out edge-spanning pedestals/frames when selecting the centered_foam_hero component."""
    if not boxes:
        return None
    in_h = max(1, full_h - 2 * pad_px)
    in_w = max(1, full_w - 2 * pad_px)
    clean: List[Tuple[int, int, int, int]] = []
    for y0, x0, y1, x1 in boxes:
        span_w = float(x1 - x0) / float(in_w)
        touches_bot = y1 >= (full_h - pad_px - 4)
        touches_lr = (x0 <= pad_px + 4) or (x1 >= full_w - pad_px - 4)
        if span_w >= 0.78 and (touches_bot or touches_lr):
            continue
        clean.append((y0, x0, y1, x1))
    return clean if clean else list(boxes)


def _filter_centered_foam_hero_sheet(
    mask_bool: np.ndarray,
    ppm: float,
    *,
    occ_above: Optional[np.ndarray] = None,
    front_centered_mask: Optional[np.ndarray] = None,
    glow_protect_mask: Optional[np.ndarray] = None,
    contrast_protect_mask: Optional[np.ndarray] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
    is_explicit_centered: bool = False,
    pad_px: int = 0,
    hero_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> np.ndarray:
    """Build 1 cohesive bridge-free centered hero piece, extending solidly behind overlapping upper sheets without corner struts."""
    work = mask_bool.copy()
    occ_b = (occ_above > 0) if (occ_above is not None and np.any(occ_above)) else None
    t_ap = (
        (true_aperture_mask > 0)
        if (true_aperture_mask is not None and true_aperture_mask.shape == work.shape and np.any(true_aperture_mask))
        else None
    )
    eff_glow_prot = glow_protect_mask
    if t_ap is not None:
        eff_glow_prot = (
            (glow_protect_mask | t_ap)
            if (glow_protect_mask is not None and glow_protect_mask.shape == work.shape)
            else t_ap
        )
        work &= ~t_ap

    # 1. Extend solidly behind any front crossing sheet (e.g. brown mast/gaff crossing white sails, or snow roof
    #    crossing a wooden cabin) so the behind sheet never develops a ragged diagonal slot along the crossing seam.
    if occ_b is not None and work.any():
        r_cross = max(2, int(round(3.5 * float(ppm))))
        k_cross = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cross + 1, 2 * r_cross + 1))
        crossed_behind = (cv2.morphologyEx(work.astype(np.uint8), cv2.MORPH_CLOSE, k_cross) > 0) & occ_b
        if eff_glow_prot is not None and eff_glow_prot.shape == work.shape:
            crossed_behind &= ~eff_glow_prot
        if crossed_behind.any():
            work |= crossed_behind

    h, w = work.shape[:2]
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(work.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return np.zeros_like(mask_bool, dtype=bool)
    ch_boxes = _filter_centered_hero_boxes(hero_boxes, h, w, pad_px)
    if ch_boxes:
        main_raw, best_cid = select_hero_aware_cc(work, ch_boxes, is_centered_hero=True)
        if best_cid <= 0:
            best_cid = 1 + int(np.argmax([int(stats[c, cv2.CC_STAT_AREA]) for c in range(1, n_cc)]))
            main_raw = lbls == best_cid
    else:
        best_cid = 1 + int(np.argmax([int(stats[c, cv2.CC_STAT_AREA]) for c in range(1, n_cc)]))
        main_raw = lbls == best_cid
    edge_mar = max(2, int(round(2.0 * float(ppm))))
    main_touches_edge = _touches_any_edge(main_raw, pad_px=pad_px, margin_px=0)
    body = _close_micro_pinholes(
        main_raw,
        ppm,
        glow_protect_mask=eff_glow_prot,
        contrast_protect_mask=contrast_protect_mask,
        true_aperture_mask=t_ap,
    )

    # Strictly keep ONLY the hero component (plus 100%-occluded hidden corridors strictly behind occ_b, e.g. chimneys
    # or crossing-mast sails). NEVER auto-bridge unoccluded corner/pedestal scraps onto a centered_foam_hero!
    if n_cc > 2 and occ_b is not None:
        bridge_px = max(3, int(math.ceil(_MIN_BRIDGE_WIDTH_MM * ppm)))
        hidden_bridge_px = max(bridge_px, int(math.ceil(3.0 * ppm)))
        other_cids = sorted(
            (cid for cid in range(1, n_cc) if cid != best_cid),
            key=lambda cid: -int(stats[cid, cv2.CC_STAT_AREA]),
        )
        hero_zone_dil: Optional[np.ndarray] = None
        if ch_boxes:
            hz = np.zeros((h, w), dtype=bool)
            for y0, x0, y1, x1 in ch_boxes:
                hz[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = True
            r_hz = max(3, int(round(4.0 * float(ppm))))
            k_hz = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_hz + 1, 2 * r_hz + 1))
            hero_zone_dil = cv2.dilate(hz.astype(np.uint8), k_hz) > 0

        for cid in other_cids:
            comp = lbls == cid
            area_mm2 = float(stats[cid, cv2.CC_STAT_AREA]) / max(ppm * ppm, 1e-6)
            if area_mm2 < _MIN_OCCLUDED_HERO_PART_MM2:
                continue
            comp_edge = _touches_any_edge(comp, pad_px=pad_px, margin_px=edge_mar)
            # Never weld a disconnected outer-edge/corner pedestal scrap onto a truly centered hero body!
            if (not main_touches_edge) and comp_edge:
                continue
            if hero_zone_dil is not None and not (comp & hero_zone_dil).any():
                continue

            # Route a 100%-occluded hidden corridor bridge strictly behind upper layer occ_b
            # (preserves chimneys, dormers, and split sail panels with ZERO visible sky/corner bridges!).
            if _max_inscribed_width_mm(comp, ppm) >= 2.0:
                hid_br = _route_hidden_corridor_bridge(body, comp, occ_b, hidden_bridge_px)
                if hid_br is not None:
                    if eff_glow_prot is not None and eff_glow_prot.shape == body.shape:
                        if (hid_br & eff_glow_prot).any():
                            continue
                    if main_touches_edge or not _touches_any_edge(hid_br, pad_px=pad_px, margin_px=0):
                        body = body | comp | hid_br

    # 2. If a front centered_foam_hero layer (e.g. hull+mast) stacks directly atop this behind centered hero
    #    (e.g. sails), extend a 0.6 mm-inset hidden coplanar landing tongue strictly underneath the front hero's
    #    sturdy body so both hero sheets laminate coplanarly (0 Z-cliff, 0 white halo peek-out!).
    if front_centered_mask is not None and np.any(front_centered_mask):
        fm = front_centered_mask > 0
        touch_band = (cv2.dilate(body.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0) & fm
        if touch_band.any():
            r_in = max(2, int(round(0.6 * float(ppm))))
            k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
            fm_inset = cv2.erode(fm.astype(np.uint8), k_in, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            if eff_glow_prot is not None and eff_glow_prot.shape == body.shape:
                fm_inset &= ~eff_glow_prot
            if not main_touches_edge:
                fm_inset[0, :] = fm_inset[-1, :] = fm_inset[:, 0] = fm_inset[:, -1] = False
            if fm_inset.any():
                # Connect any sturdy component of fm_inset that is reachable from body strictly inside fm!
                n_fi, l_fi, s_fi, _ = cv2.connectedComponentsWithStats(fm_inset.astype(np.uint8), connectivity=8)
                br_in_px = max(3, int(math.ceil(2.2 * float(ppm))))
                for fid in range(1, n_fi):
                    if float(s_fi[fid, cv2.CC_STAT_AREA]) / max(ppm * ppm, 1e-6) < 10.0:
                        continue
                    fcomp = l_fi == fid
                    if ((cv2.dilate(fcomp.astype(np.uint8), _K3) > 0) & body).any():
                        body |= fcomp
                    else:
                        hid_f = _route_hidden_corridor_bridge(body, fcomp, fm, br_in_px)
                        if hid_f is not None and (main_touches_edge or not _touches_any_edge(hid_f, pad_px=pad_px, margin_px=0)):
                            body = body | fcomp | hid_f

    # 3. Close hairline non-glow slits, narrow (< 2.5 mm) overlap slits right along occ_b, and (on explicit
    #    centered heroes) slender non-glow internal shading/deck blotches (<= 2.2 mm wide) while keeping genuine
    #    z=0 glowing windows intact.
    if occ_b is not None:
        r_sl = max(2, int(round(1.25 * float(ppm))))
        k_sl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sl + 1, 2 * r_sl + 1))
        near_occ = cv2.dilate(occ_b.astype(np.uint8), k_sl) > 0
        # Seal narrow (<= 2.5 mm) semi-enclosed bay notches carved strictly along the overlapping front layer!
        cl_slit = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, k_sl) > 0
        bay_fill = cl_slit & (~body) & near_occ
        if eff_glow_prot is not None and eff_glow_prot.shape == body.shape:
            bay_fill &= ~eff_glow_prot
        if contrast_protect_mask is not None and contrast_protect_mask.shape == body.shape:
            bay_fill &= ~contrast_protect_mask
        if main_touches_edge is False:
            bay_fill[0, :] = bay_fill[-1, :] = bay_fill[:, 0] = bay_fill[:, -1] = False
        if bay_fill.any():
            body |= bay_fill

    body = _close_micro_pinholes(
        body,
        ppm,
        glow_protect_mask=eff_glow_prot,
        contrast_protect_mask=contrast_protect_mask,
        non_glow_pinhole_mm2=(7.0 if is_explicit_centered else _MIN_NON_GLOW_PINHOLE_MM2),
        non_glow_slit_width_mm=(1.8 if is_explicit_centered else _MAX_NON_GLOW_SLIT_WIDTH_MM),
        extra_slit_mask=occ_b,
        extra_slit_width_mm=_MAX_HERO_OVERLAP_SLIT_MM,
        true_aperture_mask=t_ap,
    )
    if t_ap is not None:
        body &= ~t_ap
    return body


def _is_decorative_applique_candidate(z_map: np.ndarray, k: int, anchor_mode: str, ppm: float) -> bool:
    """Detect non-base decorative accent planes eligible for opt-in flat-glued multi-piece applique."""
    if k == 0 or anchor_mode in ("base_full", "backed_window"):
        return False
    mk = z_map == k
    if not mk.any() or float(mk.mean()) >= 0.35:
        return False
    if int(mk[0, :].any()) + int(mk[-1, :].any()) + int(mk[:, 0].any()) + int(mk[:, -1].any()) >= 2:
        return False
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
    cuttable = 0
    for cid in range(1, n_cc):
        if float(stats[cid, cv2.CC_STAT_AREA]) / max(ppm * ppm, 1e-6) >= _MIN_APPLIQUE_AREA_MM2:
            if _max_inscribed_width_mm(lbls == cid, ppm) >= _MIN_APPLIQUE_WIDTH_MM:
                cuttable += 1
    return cuttable >= 2


def _close_micro_pinholes(
    mask_bool: np.ndarray,
    ppm: float,
    max_pinhole_mm2: float = 0.5,
    *,
    glow_protect_mask: Optional[np.ndarray] = None,
    contrast_protect_mask: Optional[np.ndarray] = None,
    non_glow_pinhole_mm2: float = _MIN_NON_GLOW_PINHOLE_MM2,
    non_glow_slit_width_mm: float = _MAX_NON_GLOW_SLIT_WIDTH_MM,
    extra_slit_mask: Optional[np.ndarray] = None,
    extra_slit_width_mm: float = _MAX_HERO_OVERLAP_SLIT_MM,
    true_aperture_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Fill sub-cuttable pinholes and non-glow hairline slits without touching backed-through z=0 glowing windows."""
    holes = binary_fill_holes(mask_bool) & (~mask_bool)
    if not holes.any():
        return mask_bool
    out = mask_bool.copy()
    p2 = max(float(ppm) * float(ppm), 1e-6)
    max_px = max(2, int(round(max_pinhole_mm2 * p2)))
    has_glow = glow_protect_mask is not None and glow_protect_mask.shape == mask_bool.shape and bool(np.any(glow_protect_mask))
    has_tap = true_aperture_mask is not None and true_aperture_mask.shape == mask_bool.shape and bool(np.any(true_aperture_mask))
    has_contrast = contrast_protect_mask is not None and contrast_protect_mask.shape == mask_bool.shape
    near_extra = None
    if extra_slit_mask is not None and extra_slit_mask.shape == mask_bool.shape and np.any(extra_slit_mask):
        near_extra = cv2.dilate((extra_slit_mask > 0).astype(np.uint8), _K3) > 0

    n_h, lbls, stats, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
    for hid in range(1, n_h):
        area_px = int(stats[hid, cv2.CC_STAT_AREA])
        hm = lbls == hid
        if has_tap and float((hm & true_aperture_mask).sum()) >= 0.30 * float(max(area_px, 1)):
            continue
        if area_px <= max_px:
            out[hm] = True
            continue
        area_mm2 = float(area_px) / p2
        if has_contrast and area_mm2 >= 1.8:
            c_frac = float((hm & contrast_protect_mask).sum()) / float(max(area_px, 1))
            if c_frac >= 0.35 and _max_inscribed_width_mm(hm, ppm) >= 1.05:
                continue
        glow_frac = float((hm & glow_protect_mask).sum()) / float(max(area_px, 1)) if has_glow else 0.0
        if glow_frac >= 0.35 and area_mm2 >= 2.6:
            # Preserve legitimate backed-through glowing windows, lantern glass, moon, and cloud stars (>= 2.6 mm^2),
            # while sealing sub-cuttable <= 2.5 mm^2 confetti pinholes (e.g. tiny vehicle blinker specks).
            continue
        if area_mm2 < float(non_glow_pinhole_mm2):
            out[hm] = True
            continue
        w_mm = _max_inscribed_width_mm(hm, ppm)
        if w_mm <= float(non_glow_slit_width_mm):
            out[hm] = True
            continue
        if near_extra is not None and w_mm <= float(extra_slit_width_mm) and (hm & near_extra).any():
            out[hm] = True
    return out


def _boundary_yx(mask_bool: np.ndarray) -> np.ndarray:
    """Return Nx2 float64 (y, x) boundary coordinates of a binary mask."""
    er = cv2.erode(mask_bool.astype(np.uint8), _K3) > 0
    bnd = mask_bool & (~er)
    pts = np.argwhere(bnd)
    return pts.astype(np.float64) if len(pts) > 0 else np.argwhere(mask_bool).astype(np.float64)


def _bbox_dist(b1: Tuple[float, float, float, float], b2: Tuple[float, float, float, float]) -> float:
    dy = max(0.0, b1[0] - b2[2], b2[0] - b1[2])
    dx = max(0.0, b1[1] - b2[3], b2[1] - b1[3])
    return math.hypot(dy, dx)


def _weld_mst_bridges(
    body: np.ndarray,
    islands: List[np.ndarray],
    bridge_px: int,
    *,
    avoid_mask: Optional[np.ndarray] = None,
    valid_env: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, int]:
    """Connect disconnected islands to body via exact Prim MST over boundary points with >= 2.2 mm rounded bridges."""
    if not islands:
        return body, 0
    body_pts = _boundary_yx(body)
    if len(body_pts) == 0:
        return body, 0
    body_tree = cKDTree(body_pts)
    has_avoid = avoid_mask is not None and avoid_mask.shape == body.shape and bool(np.any(avoid_mask))
    avoid_u8 = avoid_mask.astype(np.uint8) if has_avoid else None

    def _best_edge_against_pts(p_isl: np.ndarray, target_pts: np.ndarray, target_tree: cKDTree) -> Tuple[float, Tuple[Tuple[int, int], Tuple[int, int]]]:
        if not has_avoid or len(target_pts) < 2:
            dists, idxs = target_tree.query(p_isl, k=1)
            bi = int(np.argmin(dists))
            return float(dists[bi]), (
                (int(p_isl[bi, 0]), int(p_isl[bi, 1])),
                (int(target_pts[int(idxs[bi]), 0]), int(target_pts[int(idxs[bi]), 1])),
            )
        k_q = min(6, len(target_pts))
        dists, idxs = target_tree.query(p_isl, k=k_q)
        if k_q == 1:
            dists = dists[:, None]
            idxs = idxs[:, None]
        # Evaluate top candidate pairs sorted by Euclidean distance; penalize segments crossing avoid_mask
        flat_order = np.argsort(dists.ravel())[: min(36, dists.size)]
        best_cost = float("inf")
        best_pair = ((int(p_isl[0, 0]), int(p_isl[0, 1])), (int(target_pts[0, 0]), int(target_pts[0, 1])))
        h_a, w_a = avoid_u8.shape
        for fo in flat_order:
            ri = int(fo // k_q)
            ci = int(fo % k_q)
            d_eu = float(dists[ri, ci])
            iy, ix = int(p_isl[ri, 0]), int(p_isl[ri, 1])
            ti = int(idxs[ri, ci])
            by, bx = int(target_pts[ti, 0]), int(target_pts[ti, 1])
            steps = max(2, int(math.ceil(d_eu)))
            ys_l = np.clip(np.round(np.linspace(iy, by, steps)).astype(np.int32), 0, h_a - 1)
            xs_l = np.clip(np.round(np.linspace(ix, bx, steps)).astype(np.int32), 0, w_a - 1)
            hits = int(avoid_u8[ys_l, xs_l].sum())
            # Mild tie-breaker favoring lower-y chassis edge routing over top-crossing cuts
            cost = d_eu + 8.0 * float(hits) - 0.05 * float(iy + by)
            if cost < best_cost:
                best_cost = cost
                best_pair = ((iy, ix), (by, bx))
                if hits == 0 and d_eu <= float(dists.min()) + 2.0:
                    break
        return best_cost, best_pair

    m = len(islands)
    pts_list: List[np.ndarray] = []
    trees: List[cKDTree] = []
    bboxes: List[Tuple[float, float, float, float]] = []
    best_d = [float("inf")] * m
    best_edge: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [((0, 0), (0, 0))] * m

    for i, isl in enumerate(islands):
        p = _boundary_yx(isl)
        pts_list.append(p)
        trees.append(cKDTree(p))
        bboxes.append((float(p[:, 0].min()), float(p[:, 1].min()), float(p[:, 0].max()), float(p[:, 1].max())))
        c_i, e_i = _best_edge_against_pts(p, body_pts, body_tree)
        best_d[i] = c_i
        best_edge[i] = e_i

    merged = body.astype(np.uint8)
    rad = max(1, bridge_px // 2)
    unconnected = set(range(m))
    bridges = 0
    h_m, w_m = body.shape
    while unconnected:
        u = min(unconnected, key=lambda idx: (best_d[idx], idx))
        unconnected.remove(u)
        (iy, ix), (by, bx) = best_edge[u]
        routed_detour = False
        if has_avoid:
            steps = max(2, int(math.ceil(math.hypot(iy - by, ix - bx))))
            ys_l = np.clip(np.round(np.linspace(iy, by, steps)).astype(np.int32), 0, h_m - 1)
            xs_l = np.clip(np.round(np.linspace(ix, bx, steps)).astype(np.int32), 0, w_m - 1)
            if int(avoid_u8[ys_l, xs_l].sum()) > 0:
                pad_r = max(20, bridge_px * 3)
                ry0 = max(0, min(iy, by) - pad_r)
                ry1 = min(h_m, max(iy, by) + pad_r + 1)
                rx0 = max(0, min(ix, bx) - pad_r)
                rx1 = min(w_m, max(ix, bx) + pad_r + 1)
                sub_free = ~avoid_mask[ry0:ry1, rx0:rx1]
                if valid_env is not None and valid_env.shape == body.shape:
                    sub_free = sub_free & valid_env[ry0:ry1, rx0:rx1]
                det_sub = _route_hidden_corridor_bridge(
                    (merged > 0)[ry0:ry1, rx0:rx1],
                    islands[u][ry0:ry1, rx0:rx1],
                    sub_free,
                    bridge_px,
                    min_corridor_px=max(3, bridge_px - 1),
                )
                if det_sub is not None and det_sub.any():
                    merged[islands[u]] = 1
                    merged[ry0:ry1, rx0:rx1][det_sub] = 1
                    routed_detour = True
        if not routed_detour:
            merged[islands[u]] = 1
            cv2.line(merged, (ix, iy), (bx, by), color=1, thickness=bridge_px, lineType=cv2.LINE_8)
            cv2.circle(merged, (ix, iy), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
            cv2.circle(merged, (bx, by), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
        bridges += 1

        bu = bboxes[u]
        tu = trees[u]
        pu = pts_list[u]
        for v in unconnected:
            if _bbox_dist(bu, bboxes[v]) >= best_d[v]:
                continue
            d_uv, e_uv = _best_edge_against_pts(pts_list[v], pu, tu)
            if d_uv < best_d[v]:
                best_d[v] = d_uv
                best_edge[v] = e_uv
    return merged > 0, bridges


def _heal_chromatic_shadows_on_dark_foreground(
    z_map: np.ndarray,
    lab_in: np.ndarray,
    dists_in: np.ndarray,
    pal_lab: np.ndarray,
    is_applique: Sequence[bool],
    is_centered_hero: Sequence[bool],
    fg_mask: np.ndarray,
    ppm: float,
) -> np.ndarray:
    """Reassign high-Delta-E chromatic shadow leaks on achromatic near-black foreground sheets to their hue-matched lower plane.

    Prevents dark chromatic shadows (e.g. dark wet-pavement blue with b*=-19, Delta-E ~20 to Midnight Black #17191C)
    from snapping onto an achromatic foreground silhouette sheet (L*<=22, C*<=8) and inverting alley depth consistency.
    """
    n_planes = len(pal_lab)
    if n_planes < 4:
        return z_map
    out = z_map.copy()
    p2 = max(float(ppm) * float(ppm), 1e-6)
    min_comp_px = max(16, int(round(12.0 * p2)))
    min_touch_px = max(6, int(round(2.0 * p2)))
    pal_c = np.hypot(pal_lab[:, 1], pal_lab[:, 2])
    pix_a = lab_in[:, :, 1]
    pix_b = lab_in[:, :, 2]
    pix_c = np.hypot(pix_a, pix_b)

    for k in range(3, n_planes):
        if is_applique[k] or is_centered_hero[k]:
            continue
        if float(pal_lab[k, 0]) > 22.0 or float(pal_c[k]) > 8.0:
            continue
        chrom_lowers = [
            d for d in range(1, k)
            if (not is_applique[d]) and (not is_centered_hero[d]) and float(pal_c[d]) >= 16.0
        ]
        if not chrom_lowers:
            continue
        cand_px = (out == k) & fg_mask & (dists_in[:, :, k] >= 14.0) & (pix_c >= 12.0)
        if not cand_px.any():
            continue
        cy, cx = np.nonzero(cand_px)
        pa = pix_a[cy, cx]
        pb = pix_b[cy, cx]
        pc = np.maximum(pix_c[cy, cx], 1e-6)
        dk = dists_in[cy, cx, k]
        best_d = np.full(len(cy), -1, dtype=np.int32)
        best_dist = np.full(len(cy), 999.0, dtype=np.float32)
        for d in chrom_lowers:
            cos_h = (pa * float(pal_lab[d, 1]) + pb * float(pal_lab[d, 2])) / (pc * float(pal_c[d]))
            dd = dists_in[cy, cx, d]
            ok_d = (cos_h >= 0.72) & (dd <= 36.0) & (dd <= dk + 14.0) & (dd < best_dist)
            best_d = np.where(ok_d, d, best_d)
            best_dist = np.where(ok_d, dd, best_dist)
        matched = best_d >= 0
        if not matched.any():
            continue
        for d in chrom_lowers:
            dm = np.zeros_like(fg_mask, dtype=bool)
            sel = best_d == d
            if not np.any(sel):
                continue
            dm[cy[sel], cx[sel]] = True
            n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(dm.astype(np.uint8), connectivity=8)
            for cid in range(1, n_cc):
                a_px = int(stats[cid, cv2.CC_STAT_AREA])
                if a_px < min_touch_px:
                    continue
                comp = lbls == cid
                if a_px >= min_comp_px:
                    out[comp] = d
                else:
                    ring = (cv2.dilate(comp.astype(np.uint8), _K3) > 0) & (~comp)
                    if (ring & (out == d)).any():
                        out[comp] = d
    return out


def _detect_dual_centered_hero_mask(
    mk: np.ndarray,
    occ_above: Optional[np.ndarray],
    hero_boxes: Optional[Sequence[Tuple[int, int, int, int]]],
    ppm: float,
    *,
    glow_protect_mask: Optional[np.ndarray] = None,
    max_heroes: int = _MAX_APPLIQUE_PIECES,
) -> Optional[Tuple[np.ndarray, List[Dict[str, Any]]]]:
    """Detect >=2 sturdy declared floating hero components on a centered_foam_hero plane without deleting Hero #2/#3/#4."""
    if not mk.any() or not hero_boxes or len(hero_boxes) < 2:
        return None
    h, w = mk.shape[:2]
    ch_boxes = _filter_centered_hero_boxes(hero_boxes, h, w, pad_px=0)
    if not ch_boxes or len(ch_boxes) < 2:
        return None

    work = mk.copy()
    if occ_above is not None and np.any(occ_above):
        r_cross = max(2, int(round(3.5 * float(ppm))))
        k_cross = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cross + 1, 2 * r_cross + 1))
        crossed = (cv2.morphologyEx(work.astype(np.uint8), cv2.MORPH_CLOSE, k_cross) > 0) & (occ_above > 0)
        if glow_protect_mask is not None and glow_protect_mask.shape == work.shape:
            crossed &= ~glow_protect_mask
        if crossed.any():
            work |= crossed

    n_cc, lbls, stats, centroids = cv2.connectedComponentsWithStats(work.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return None
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f

    # Pre-filter sturdy floating hero CCs (>=45 mm^2, >=4.0 mm envelope core width, >=2.0 mm cuttable wall width, <2 edges touched).
    valid_ccs: Dict[int, Tuple[np.ndarray, float, float]] = {}
    for cid in range(1, n_cc):
        area_px = int(stats[cid, cv2.CC_STAT_AREA])
        area_mm2 = float(area_px) / p2
        if area_mm2 < 45.0:
            continue
        comp = lbls == cid
        edges = (
            int(comp[0, :].any())
            + int(comp[-1, :].any())
            + int(comp[:, 0].any())
            + int(comp[:, -1].any())
        )
        if edges >= 2:
            continue
        wall_w_mm = _max_inscribed_width_mm(comp, ppm_f)
        if wall_w_mm < _MIN_APPLIQUE_WIDTH_MM:
            continue
        core_w_mm = max(wall_w_mm, _max_inscribed_width_mm(binary_fill_holes(comp), ppm_f))
        if core_w_mm < 4.0:
            continue
        valid_ccs[cid] = (comp, area_mm2, wall_w_mm)
    if len(valid_ccs) < 2:
        return None

    # Greedily match EVERY distinct declared hero box to its best distinct valid CC (preserving Hero #2, #3, #4...).
    hero_cap = max(2, min(int(max_heroes), len(ch_boxes)))
    matched_cids: List[int] = []
    used_cids: set[int] = set()
    box_scores: List[Tuple[int, int, int]] = []
    for bi, (y0, x0, y1, x1) in enumerate(ch_boxes):
        ry0, ry1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
        rx0, rx1 = max(0, min(w, int(x0))), max(0, min(w, int(x1)))
        if ry1 <= ry0 or rx1 <= rx0:
            continue
        for cid, (comp, _area_mm2, _wall_w) in valid_ccs.items():
            ov = int(comp[ry0:ry1, rx0:rx1].sum())
            min_ov = max(25, int(round(0.15 * float(stats[cid, cv2.CC_STAT_AREA]))))
            if ov >= min_ov:
                box_scores.append((ov, bi, cid))
    box_scores.sort(reverse=True)
    used_boxes: set[int] = set()
    for _ov, bi, cid in box_scores:
        if bi in used_boxes or cid in used_cids:
            continue
        used_boxes.add(bi)
        used_cids.add(cid)
        matched_cids.append(cid)
        if len(matched_cids) >= hero_cap:
            break
    if len(matched_cids) < 2:
        return None

    combined = np.zeros((h, w), dtype=bool)
    pieces: List[Dict[str, Any]] = []
    k_diam_op = max(3, int(round(1.4 * ppm_f)) | 1)
    k_op_chk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam_op, k_diam_op))
    k3_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    min_rib_r_px = 0.80 * ppm_f
    for cid in matched_cids[:hero_cap]:
        comp_raw, _a_raw, _w_raw = valid_ccs[cid]
        clean_c = _close_micro_pinholes(
            comp_raw,
            ppm_f,
            glow_protect_mask=glow_protect_mask,
            non_glow_pinhole_mm2=7.0,
            non_glow_slit_width_mm=1.8,
        )
        # If internal decorative cutouts (e.g. patterned chevron stripes on hot-air balloons) leave sub-1.4 mm
        # internal ribs that peel hardening would shatter into fragments, gently thicken ONLY those thin ribs
        # strictly inside the hero's outer envelope (zero outer silhouette bloat, 100% peel-safe!).
        op_cc = int(cv2.connectedComponents(cv2.morphologyEx(clean_c.astype(np.uint8), cv2.MORPH_OPEN, k_op_chk), connectivity=8)[0] - 1)
        if op_cc > 1:
            env = binary_fill_holes(clean_c)
            for _ in range(4):
                dt_c = cv2.distanceTransform(
                    np.pad(clean_c.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                thick_core = dt_c >= min_rib_r_px
                if thick_core.any():
                    d_core = cv2.distanceTransform((~thick_core).astype(np.uint8), cv2.DIST_L2, 5)
                    thin_ribs = clean_c & (d_core > min_rib_r_px)
                else:
                    thin_ribs = clean_c
                if not thin_ribs.any():
                    break
                clean_c = clean_c | ((cv2.dilate(thin_ribs.astype(np.uint8), k3_el) > 0) & env)
                if int(cv2.connectedComponents(cv2.morphologyEx(clean_c.astype(np.uint8), cv2.MORPH_OPEN, k_op_chk), connectivity=8)[0] - 1) <= 1:
                    break
        combined |= clean_c
        ys_c, xs_c = np.where(clean_c)
        if ys_c.size == 0:
            continue
        a_mm2 = float(ys_c.size) / p2
        mw_mm = _max_inscribed_width_mm(clean_c, ppm_f)
        cx_f, cy_f = float(xs_c.mean()), float(ys_c.mean())
        bx0, by0 = int(xs_c.min()), int(ys_c.min())
        bw, bh = int(xs_c.max() - bx0 + 1), int(ys_c.max() - by0 + 1)
        pieces.append({
            "piece_idx": 0,
            "area_mm2": round(a_mm2, 2),
            "max_width_mm": round(mw_mm, 2),
            "centroid_px": [round(cx_f, 1), round(cy_f, 1)],
            "centroid_mm": [round(cx_f / ppm_f, 2), round(cy_f / ppm_f, 2)],
            "bbox_px": [bx0, by0, bw, bh],
        })
    if len(pieces) < 2:
        return None
    pieces.sort(key=lambda p: -p["area_mm2"])
    for idx_p, pc in enumerate(pieces):
        pc["piece_idx"] = idx_p
    return combined, pieces


def _try_promote_island_backed(
    island_mask: np.ndarray,
    k: int,
    masks: List[np.ndarray],
    pal_lab: np.ndarray,
    is_applique: Sequence[bool],
    occ_above: np.ndarray,
) -> bool:
    """Promote an unobstructed, simply-connected foreground island to a compatible deeper plane if all sheets stay 1-CC."""
    if k < 2 or (island_mask & occ_above).any():
        return False
    # Reject hollow rings/annuli whose removal would isolate an interior floating island on lower sheets.
    if (binary_fill_holes(island_mask) & (~island_mask)).any():
        return False
    dil = cv2.dilate(island_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
    best_d, best_de = -1, _MAX_PROMOTE_DE + 1.0
    for d in range(k - 1, -1, -1):
        if is_applique[d]:
            continue
        de = float(np.linalg.norm(pal_lab[k] - pal_lab[d]))
        if de > _MAX_PROMOTE_DE or de >= best_de or not np.all(masks[d][island_mask]):
            continue
        if all(is_applique[j] or np.all(masks[j][dil]) for j in range(d + 1, k)):
            best_d, best_de = d, de
    if best_d < 0:
        return False
    # Verify carving island_mask never increases the component count of any intermediate structural sheet.
    for j in range(best_d + 1, k):
        if is_applique[j]:
            continue
        cc_before = int(cv2.connectedComponents(masks[j].astype(np.uint8), connectivity=8)[0])
        rem_j = masks[j] & (~island_mask)
        if not rem_j.any() or int(cv2.connectedComponents(rem_j.astype(np.uint8), connectivity=8)[0]) > max(2, cc_before):
            return False
    for j in range(best_d + 1, k):
        if not is_applique[j]:
            masks[j][island_mask] = False
    return True


def _try_absorb_diecut_island_lower(
    island_mask: np.ndarray,
    k: int,
    masks: List[np.ndarray],
    pal_lab: np.ndarray,
    is_applique: Sequence[bool],
    occ_above: np.ndarray,
    ppm: float,
    max_de: float = 35.0,
) -> bool:
    """Absorb a blocked die-cut island into a color-compatible lower plane d < k without bridges or empty holes."""
    if k < 1:
        return False
    cands: List[Tuple[float, int]] = []
    for d in range(k - 1, -1, -1):
        if is_applique[d]:
            continue
        if not bool(np.all(masks[d][island_mask])):
            continue
        de = float(np.linalg.norm(pal_lab[k] - pal_lab[d]))
        if de <= max_de:
            cands.append((de, d))
    if not cands:
        return False
    # Prefer closest color match; break ties by highest (closest adjacent) lower plane d.
    cands.sort(key=lambda item: (round(item[0], 3), -item[1]))

    p2 = max(float(ppm) * float(ppm), 1e-6)
    raw_reveal = island_mask & (~occ_above)
    if not raw_reveal.any():
        return True

    clean_reveal = np.zeros_like(raw_reveal, dtype=bool)
    n_rc, rlbl, rstats, _ = cv2.connectedComponentsWithStats(raw_reveal.astype(np.uint8), connectivity=8)
    for rcid in range(1, n_rc):
        if float(rstats[rcid, cv2.CC_STAT_AREA]) / p2 < _MIN_NOISE_AREA_MM2:
            continue
        rcomp = rlbl == rcid
        if _max_inscribed_width_mm(rcomp, ppm) >= 1.2:
            clean_reveal |= rcomp

    for _de, d in cands:
        if d == k - 1:
            return True
        if not clean_reveal.any():
            continue
        can_carve = True
        for j in range(d + 1, k):
            if is_applique[j]:
                continue
            cc_before = int(cv2.connectedComponents(masks[j].astype(np.uint8), connectivity=8)[0])
            rem_j = masks[j] & (~clean_reveal)
            if not rem_j.any() or int(cv2.connectedComponents(rem_j.astype(np.uint8), connectivity=8)[0]) > max(2, cc_before):
                can_carve = False
                break
        if can_carve:
            for j in range(d + 1, k):
                if not is_applique[j]:
                    masks[j][clean_reveal] = False
            return True
    return False


def _route_hidden_corridor_bridge(
    body: np.ndarray,
    isl: np.ndarray,
    occ_above: np.ndarray,
    bridge_px: int,
    *,
    min_corridor_px: int = 0,
) -> Optional[np.ndarray]:
    """Return a bridge mask routed strictly inside occ_above (0 pixels in ~occ_above), or None if no corridor."""
    occ_eff = occ_above
    if min_corridor_px >= 3:
        r_min = max(1, int(min_corridor_px) // 2)
        k_min = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_min + 1, 2 * r_min + 1))
        occ_core = cv2.erode(occ_above.astype(np.uint8), k_min, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if not occ_core.any():
            return None
        # Allow start/goal collars right at body/isl boundaries while requiring the interior span to stay >= min_corridor_px wide.
        collar = (cv2.dilate((body | isl).astype(np.uint8), k_min) > 0) & occ_above
        occ_eff = occ_core | collar
    corridor = body | isl | occ_eff
    n_cc, lbls = cv2.connectedComponents(corridor.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return None
    b_vals = np.unique(lbls[body])
    i_vals = np.unique(lbls[isl])
    shared = [int(v) for v in b_vals if v > 0 and v in i_vals]
    if not shared:
        return None

    from collections import deque

    h, w = body.shape
    start_mask = (cv2.dilate(isl.astype(np.uint8), _K3) > 0) & occ_eff
    goal_mask = (cv2.dilate(body.astype(np.uint8), _K3) > 0) & occ_eff
    if not start_mask.any() or not goal_mask.any():
        # Directly touching already
        return np.zeros_like(body, dtype=bool)

    sy, sx = np.nonzero(start_mask)
    visited = np.zeros((h, w), dtype=bool)
    parent = np.full((h, w), -1, dtype=np.int32)
    q = deque()
    for y, x in zip(sy.tolist(), sx.tolist()):
        visited[y, x] = True
        q.append((y, x))

    hit = None
    while q:
        cy, cx = q.popleft()
        if goal_mask[cy, cx]:
            hit = (cy, cx)
            break
        y0 = max(0, cy - 1)
        y1 = min(h, cy + 2)
        x0 = max(0, cx - 1)
        x1 = min(w, cx + 2)
        p_idx = cy * w + cx
        for ny in range(y0, y1):
            for nx in range(x0, x1):
                if (ny != cy or nx != cx) and occ_eff[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    parent[ny, nx] = p_idx
                    q.append((ny, nx))

    if hit is None:
        return None

    br_u8 = np.zeros((h, w), dtype=np.uint8)
    cur = hit[0] * w + hit[1]
    while cur >= 0:
        py, px = divmod(cur, w)
        br_u8[py, px] = 1
        cur = int(parent[py, px])

    rad = max(1, bridge_px // 2)
    k_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))
    br_thick = (cv2.dilate(br_u8, k_br) > 0) & occ_above
    # Preserve the exact 1-px corridor backbone guaranteed inside occ_above
    return br_thick | (br_u8 > 0)


def bridge_or_ground_declared_hero_island(
    body: np.ndarray,
    isl: np.ndarray,
    ppm: float,
    *,
    is_framed: bool,
    pad_px: int = 0,
    base_mask: Optional[np.ndarray] = None,
    max_border_gap_mm: float = 4.0,
    max_sheet_gap_mm: float = 3.5,
) -> Optional[np.ndarray]:
    """Bridge or flush-ground a disconnected declared hero component across a tiny <=4.0 mm border or <=3.5 mm sheet gap."""
    h, w = body.shape[:2]
    ppm_f = max(float(ppm), 1e-6)
    strut_px = max(4, int(math.ceil(2.4 * ppm_f)))
    ys, xs = np.where(isl)
    if ys.size == 0:
        return None
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())

    # 1. Framed shadowbox: flush vertical base grounding to bottom bezel or horizontal join to side bezel (<= 4.0 mm).
    if is_framed and pad_px > 0:
        inner_bot = h - pad_px - 1
        inner_left = pad_px
        inner_right = w - pad_px - 1
        dist_bot_mm = max(0.0, float(inner_bot - y_max) / ppm_f)
        dist_left_mm = max(0.0, float(x_min - inner_left) / ppm_f)
        dist_right_mm = max(0.0, float(inner_right - x_max) / ppm_f)
        if dist_bot_mm <= max_border_gap_mm:
            band_h = max(2, int(round(1.5 * ppm_f)))
            bot_xs = np.nonzero(isl[max(y_min, y_max - band_h):y_max + 1, :].any(axis=0))[0]
            if bot_xs.size > 0:
                gx0, gx1 = int(bot_xs.min()), int(bot_xs.max())
                if (gx1 - gx0 + 1) < strut_px:
                    mid = (gx0 + gx1) // 2
                    gx0 = max(inner_left, mid - strut_px // 2)
                    gx1 = min(inner_right, gx0 + strut_px - 1)
                join = np.zeros((h, w), dtype=bool)
                join[max(y_min, y_max - 1):min(h, inner_bot + 2), gx0:gx1 + 1] = True
                if (join & body).any():
                    return join
        side_gap = min(dist_left_mm, dist_right_mm)
        if side_gap <= max_border_gap_mm:
            band_w = max(2, int(round(1.5 * ppm_f)))
            join = np.zeros((h, w), dtype=bool)
            if dist_left_mm <= dist_right_mm:
                side_ys = np.nonzero(isl[:, x_min:min(x_max + 1, x_min + band_w)].any(axis=1))[0]
                if side_ys.size > 0:
                    gy0, gy1 = int(side_ys.min()), int(side_ys.max())
                    if (gy1 - gy0 + 1) < strut_px:
                        mid = (gy0 + gy1) // 2
                        gy0 = max(pad_px, mid - strut_px // 2)
                        gy1 = min(inner_bot, gy0 + strut_px - 1)
                    join[gy0:gy1 + 1, max(0, inner_left - 1):x_min + 2] = True
            else:
                side_ys = np.nonzero(isl[:, max(x_min, x_max - band_w):x_max + 1].any(axis=1))[0]
                if side_ys.size > 0:
                    gy0, gy1 = int(side_ys.min()), int(side_ys.max())
                    if (gy1 - gy0 + 1) < strut_px:
                        mid = (gy0 + gy1) // 2
                        gy0 = max(pad_px, mid - strut_px // 2)
                        gy1 = min(inner_bot, gy0 + strut_px - 1)
                    join[gy0:gy1 + 1, max(0, x_max - 1):min(w, inner_right + 2)] = True
            if (join & body).any():
                return join

    # 2. Short <= 3.5 mm sheet-to-sheet join (e.g. cat to dark alley border or roof surfboard to camper van roof).
    body_pts = _boundary_yx(body)
    isl_pts = _boundary_yx(isl)
    if len(body_pts) == 0 or len(isl_pts) == 0:
        return None
    dists, idxs = cKDTree(body_pts).query(isl_pts, k=1)
    bi = int(np.argmin(dists))
    min_d_mm = float(dists[bi]) / ppm_f
    if min_d_mm > max_sheet_gap_mm:
        return None

    iy, ix = int(isl_pts[bi, 0]), int(isl_pts[bi, 1])
    by, bx = int(body_pts[int(idxs[bi]), 0]), int(body_pts[int(idxs[bi]), 1])
    clip_m = (base_mask > 0) if (base_mask is not None and not is_framed and base_mask.shape == (h, w)) else None

    # Prefer a clean vertical strut when body lies directly beneath isl within <= max_sheet_gap_mm (roof-mounted hero!).
    max_gap_px = int(math.ceil(max_sheet_gap_mm * ppm_f))
    if by > iy:
        best_v: Optional[Tuple[int, int, int, int]] = None
        for col_x in range(x_min, x_max + 1):
            iy_col = np.nonzero(isl[:, col_x])[0]
            if iy_col.size == 0:
                continue
            bot_y = int(iy_col.max())
            y_hi = min(h, bot_y + max_gap_px + 2)
            by_col = np.nonzero(body[bot_y + 1:y_hi, col_x])[0]
            if by_col.size == 0:
                continue
            gap_px = int(by_col.min()) + 1
            # Prefer shortest gap, breaking ties toward the horizontal center of isl.
            dist_center = abs(col_x - (x_min + x_max) // 2)
            key = (gap_px, dist_center)
            if best_v is None or key < (best_v[0], best_v[1]):
                best_v = (gap_px, dist_center, col_x, bot_y)
        if best_v is not None:
            gap_px, _, vx, vy0 = best_v
            vy1 = min(h - 1, vy0 + gap_px + 1)
            join_u8 = np.zeros((h, w), dtype=np.uint8)
            cv2.line(join_u8, (vx, max(0, vy0 - 1)), (vx, vy1), color=1, thickness=strut_px, lineType=cv2.LINE_8)
            rad = max(1, strut_px // 2)
            cv2.circle(join_u8, (vx, max(0, vy0 - 1)), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
            cv2.circle(join_u8, (vx, vy1), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
            join_m = (join_u8 > 0) & clip_m if clip_m is not None else (join_u8 > 0)
            if int(cv2.connectedComponents((body | isl | join_m).astype(np.uint8), connectivity=8)[0] - 1) == 1:
                return join_m

    join_u8 = np.zeros((h, w), dtype=np.uint8)
    cv2.line(join_u8, (ix, iy), (bx, by), color=1, thickness=strut_px, lineType=cv2.LINE_8)
    rad = max(1, strut_px // 2)
    cv2.circle(join_u8, (ix, iy), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
    cv2.circle(join_u8, (bx, by), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
    join_m = (join_u8 > 0) & clip_m if clip_m is not None else (join_u8 > 0)
    if int(cv2.connectedComponents((body | isl | join_m).astype(np.uint8), connectivity=8)[0] - 1) == 1:
        return join_m
    return join_u8 > 0


def _reassign_dropped_orphans_to_adjacent_lower(
    orphans: Sequence[np.ndarray],
    k: int,
    masks: List[np.ndarray],
    pal_lab: np.ndarray,
    is_applique: Sequence[bool],
    is_centered_hero: Optional[Sequence[bool]],
    occ_above: np.ndarray,
    z_struct_full: np.ndarray,
    valid_in_full: Optional[np.ndarray],
    border_ring: Optional[np.ndarray],
) -> None:
    """Reassign dropped non-hero components strictly to the lowest-Delta-E physically touching lower layer d < k."""
    if not orphans or k < 2:
        return
    k5 = np.ones((5, 5), dtype=np.uint8)
    for orph in orphans:
        orph_exp = orph & (~occ_above)
        if border_ring is not None and border_ring.shape == orph_exp.shape:
            orph_exp = orph_exp & (~border_ring)
        if valid_in_full is not None and valid_in_full.shape == orph_exp.shape:
            orph_exp = orph_exp & valid_in_full
        exp_px = int(orph_exp.sum())
        if exp_px == 0:
            continue
        ring = (cv2.dilate(orph_exp.astype(np.uint8), k5) > 0) & (~orph_exp)
        if valid_in_full is not None and valid_in_full.shape == ring.shape:
            ring &= valid_in_full
        if not ring.any():
            continue
        r_vals = z_struct_full[ring]
        lower_vals = r_vals[(r_vals >= 0) & (r_vals < k)]
        if lower_vals.size == 0:
            continue
        u_vals, u_cnts = np.unique(lower_vals, return_counts=True)
        tot_low = float(u_cnts.sum())
        eligible: List[Tuple[int, float]] = []
        for d_raw, cnt_raw in zip(u_vals.tolist(), u_cnts.tolist()):
            d = int(d_raw)
            if is_applique[d] or (is_centered_hero is not None and d < len(is_centered_hero) and is_centered_hero[d]):
                continue
            if float((orph_exp & masks[d]).sum()) < 0.85 * float(exp_px):
                continue
            eligible.append((d, float(cnt_raw) / max(tot_low, 1.0)))
        if not eligible:
            continue
        touching = [d for d, share in eligible if share >= 0.08]
        if not touching:
            touching = [max(eligible, key=lambda item: item[1])[0]]
        target_d = min(touching, key=lambda d: (round(float(np.linalg.norm(pal_lab[k] - pal_lab[d])), 3), -d))
        touch_de = float(np.linalg.norm(pal_lab[k] - pal_lab[target_d]))
        # Prevent severe color-clash orphan reassignment (e.g. disconnected snow roof falling onto a turquoise river
        # when a light snow/ice structural sheet d_low already backs >=85% of orph_exp cleanly underneath!).
        if touch_de > 28.0:
            better_lows: List[Tuple[float, int]] = []
            for d_low in range(k - 1, -1, -1):
                if d_low == target_d or is_applique[d_low] or (is_centered_hero is not None and d_low < len(is_centered_hero) and is_centered_hero[d_low]):
                    continue
                de_low = float(np.linalg.norm(pal_lab[k] - pal_lab[d_low]))
                if de_low > 22.0 or de_low > touch_de - 15.0:
                    continue
                if float((orph_exp & masks[d_low]).sum()) < 0.85 * float(exp_px):
                    continue
                can_carve = True
                for jc in range(d_low + 1, k):
                    if is_applique[jc] or (is_centered_hero is not None and jc < len(is_centered_hero) and is_centered_hero[jc]):
                        continue
                    rem_jc = masks[jc] & (~orph_exp)
                    if not rem_jc.any() or int(cv2.connectedComponents(rem_jc.astype(np.uint8), connectivity=8)[0] - 1) > 1:
                        can_carve = False
                        break
                if can_carve:
                    better_lows.append((round(de_low, 3), -d_low))
            if better_lows:
                better_lows.sort()
                target_d = -better_lows[0][1]
        z_struct_full[orph_exp] = target_d
        if target_d < k - 1:
            for j in range(target_d + 1, k):
                if is_applique[j] or (is_centered_hero is not None and j < len(is_centered_hero) and is_centered_hero[j]):
                    continue
                rem_j = masks[j] & (~orph_exp)
                if rem_j.any():
                    masks[j] = rem_j


def _resolve_structural_sheet(
    k: int,
    masks: List[np.ndarray],
    pal_lab: np.ndarray,
    is_applique: Sequence[bool],
    ppm: float,
    is_framed: bool,
    allow_multipiece_applique: bool = False,
    z_own_k_full: Optional[np.ndarray] = None,
    glow_protect_mask: Optional[np.ndarray] = None,
    hero_boxes_k: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    other_hero_boxes_k: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    pad_px: int = 0,
    z_struct_full: Optional[np.ndarray] = None,
    valid_in_full: Optional[np.ndarray] = None,
    border_ring: Optional[np.ndarray] = None,
    is_centered_hero: Optional[Sequence[bool]] = None,
    reassign_orphans: bool = False,
    is_landform_role: bool = False,
    true_aperture_mask: Optional[np.ndarray] = None,
    amodal_protected: bool = False,
) -> Tuple[int, int, int, Optional[np.ndarray]]:
    """Enforce strictly 1 connected component on structural sheet k; return (bridges, promoted, dropped, detached_applique_mask)."""
    mk = masks[k]
    eff_glow_prot = glow_protect_mask
    if true_aperture_mask is not None and true_aperture_mask.shape == mk.shape and true_aperture_mask.any():
        eff_glow_prot = true_aperture_mask if eff_glow_prot is None else (eff_glow_prot | true_aperture_mask)
    non_glow_pin_lim = (
        42.0
        if (is_framed and is_landform_role)
        else (9.0 if is_framed else _MIN_NON_GLOW_PINHOLE_MM2)
    )
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return 0, 0, 0, None
    if n_cc == 2:
        if k > 0 and (not is_framed) and (not amodal_protected) and float(stats[1, cv2.CC_STAT_AREA]) / max(ppm * ppm, 1e-6) < _MIN_NOISE_AREA_MM2:
            masks[k] = np.zeros_like(mk, dtype=bool)
            return 0, 0, 1, None
        h_mk2, w_mk2 = mk.shape[:2]
        hb_prot2 = None
        if hero_boxes_k:
            hb_prot2 = np.zeros((h_mk2, w_mk2), dtype=bool)
            for y0_b, x0_b, y1_b, x1_b in hero_boxes_k:
                hb_prot2[max(0, min(h_mk2, int(y0_b))):max(0, min(h_mk2, int(y1_b))), max(0, min(w_mk2, int(x0_b))):max(0, min(w_mk2, int(x1_b)))] = True
        masks[k] = _close_micro_pinholes(
            mk,
            ppm,
            glow_protect_mask=eff_glow_prot,
            contrast_protect_mask=hb_prot2,
            non_glow_pinhole_mm2=non_glow_pin_lim,
            true_aperture_mask=true_aperture_mask,
        )
        return 0, 0, 0, None

    main_id = int(lbls[0, 0]) if (is_framed and lbls[0, 0] > 0) else (
        1 + int(np.argmax([int(stats[cid, cv2.CC_STAT_AREA]) for cid in range(1, n_cc)]))
    )
    body = lbls == main_id
    other_ids = sorted((c for c in range(1, n_cc) if c != main_id), key=lambda c: -int(stats[c, cv2.CC_STAT_AREA]))
    occ_above = np.zeros_like(mk, dtype=bool)
    occ_above_struct = np.zeros_like(mk, dtype=bool)
    for up in range(k + 1, len(masks)):
        occ_above |= masks[up]
        if not is_applique[up]:
            occ_above_struct |= masks[up]

    # Build declared hero lookup mask for sheet k so foreground focal heroes are NEVER deleted by single-CC pruning!
    h_mk, w_mk = mk.shape[:2]
    hero_mask_k = np.zeros((h_mk, w_mk), dtype=bool)
    if hero_boxes_k:
        for y0, x0, y1, x1 in hero_boxes_k:
            ry0, ry1 = max(0, min(h_mk, int(y0))), max(0, min(h_mk, int(y1)))
            rx0, rx1 = max(0, min(w_mk, int(x0))), max(0, min(w_mk, int(x1)))
            if ry1 > ry0 and rx1 > rx0:
                hero_mask_k[ry0:ry1, rx0:rx1] = True
    has_hero_k = bool(hero_mask_k.any())
    other_hero_mask_k = np.zeros((h_mk, w_mk), dtype=bool)
    if other_hero_boxes_k:
        for y0, x0, y1, x1 in other_hero_boxes_k:
            ry0, ry1 = max(0, min(h_mk, int(y0))), max(0, min(h_mk, int(y1)))
            rx0, rx1 = max(0, min(w_mk, int(x0))), max(0, min(w_mk, int(x1)))
            if ry1 > ry0 and rx1 > rx0:
                other_hero_mask_k[ry0:ry1, rx0:rx1] = True
        if has_hero_k:
            other_hero_mask_k &= ~hero_mask_k
    has_other_hero_k = bool(other_hero_mask_k.any())

    bridge_px = max(3, int(math.ceil(_MIN_BRIDGE_WIDTH_MM * ppm)))
    body_pts = _boundary_yx(body)
    body_tree = cKDTree(body_pts) if len(body_pts) > 0 else None

    to_bridge: List[np.ndarray] = []
    dropped_orphans: List[np.ndarray] = []
    detached_applique = np.zeros_like(mk, dtype=bool)
    promoted = dropped = hidden_bridges = 0
    for cid in other_ids:
        isl = lbls == cid
        isl_px = int(stats[cid, cv2.CC_STAT_AREA])
        isl_area_mm2 = float(isl_px) / max(ppm * ppm, 1e-6)
        if isl_area_mm2 < _MIN_NOISE_AREA_MM2:
            dropped += 1
            dropped_orphans.append(isl)
            continue

        # Declared foreground hero guard: NEVER delete a declared hero component (>= 36 mm^2)!
        # First try clean short grounding (<= 4.0 mm to bottom/side bezel) or short sheet join (<= 3.5 mm, e.g. cat
        # paws to alley bezel or surfboard to camper roof); else if framed with allow_multipiece_applique=True and
        # resting cleanly atop a solid lower layer, preserve it as a FLAT_GLUE applique piece!
        isl_is_hero = bool(
            has_hero_k
            and isl_area_mm2 >= 36.0
            and int((isl & hero_mask_k).sum()) >= max(25, int(round(0.15 * float(isl_px))))
        )
        # On multi-hero die-cuts, never bridge an island sitting inside ANOTHER hero's bbox (e.g. wave curl streak)
        # across onto sheet k's own focal hero (e.g. camper van) — let the lower hero sheet absorb it cleanly!
        if (
            (not is_framed)
            and (not isl_is_hero)
            and has_hero_k
            and has_other_hero_k
            and int((isl & other_hero_mask_k).sum()) >= max(16, int(round(0.25 * float(isl_px))))
        ):
            if isl_area_mm2 >= 20.0 and _try_absorb_diecut_island_lower(
                isl, k, masks, pal_lab, is_applique, occ_above, ppm, max_de=38.0
            ):
                promoted += 1
            else:
                dropped += 1
                dropped_orphans.append(isl)
            continue
        # Never bridge a phantom disconnected island that has almost zero pixels belonging to sheet k itself
        # and zero surviving upper-layer pixels above it (e.g. wave foam dropped from L05 lingering on L02!),
        # UNLESS it sits squarely inside sheet k's own declared hero bbox on a non-framed die-cut (preserving
        # curling wave crests on L02 when upper disconnected white highlights cannot exist as 2-piece foam!).
        in_own_hero_crest = bool(
            (not is_framed)
            and has_hero_k
            and isl_area_mm2 >= 6.0
            and int((isl & hero_mask_k).sum()) >= max(16, int(round(0.40 * float(isl_px))))
        )
        if (
            (not isl_is_hero)
            and (not in_own_hero_crest)
            and z_own_k_full is not None
            and z_own_k_full.shape == isl.shape
            and not (isl & occ_above).any()
            and float((isl & z_own_k_full).sum()) < 0.15 * float(max(isl_px, 1))
        ):
            dropped += 1
            dropped_orphans.append(isl)
            continue

        if isl_is_hero:
            hero_join = bridge_or_ground_declared_hero_island(
                body,
                isl,
                ppm,
                is_framed=is_framed,
                pad_px=pad_px,
                base_mask=masks[0] if masks else None,
                max_border_gap_mm=4.0,
                max_sheet_gap_mm=3.5,
            )
            if hero_join is not None:
                body = body | isl | hero_join
                hidden_bridges += 1
                body_pts = _boundary_yx(body)
                body_tree = cKDTree(body_pts) if len(body_pts) > 0 else None
                continue
            if is_framed and allow_multipiece_applique and _max_inscribed_width_mm(isl, ppm) >= _MIN_APPLIQUE_WIDTH_MM:
                has_solid_host = any(
                    (not is_applique[j]) and float((isl & masks[j]).sum()) >= 0.85 * float(max(isl_px, 1))
                    for j in range(k - 1, -1, -1)
                )
                if has_solid_host:
                    detached_applique |= isl
                    continue

        if _try_promote_island_backed(isl, k, masks, pal_lab, is_applique, occ_above):
            promoted += 1
            continue

        # Measure exposed sky-crossing span of the shortest straight bridge before welding.
        exposed_span_mm = 0.0
        exposed_struct_span_mm = 0.0
        dist_to_body_mm = 0.0
        crosses_glow = False
        ground_anchor_ok = False
        direct_br: Optional[np.ndarray] = None
        if body_tree is not None:
            isl_pts = _boundary_yx(isl)
            if len(isl_pts) > 0:
                dists, idxs = body_tree.query(isl_pts, k=1)
                bi = int(np.argmin(dists))
                dist_to_body_mm = float(dists[bi]) / max(float(ppm), 1e-6)
                iy, ix = int(isl_pts[bi, 0]), int(isl_pts[bi, 1])
                by, bx = int(body_pts[int(idxs[bi]), 0]), int(body_pts[int(idxs[bi]), 1])
                br_m_u8 = np.zeros_like(mk, dtype=np.uint8)
                cv2.line(br_m_u8, (ix, iy), (bx, by), color=1, thickness=bridge_px, lineType=cv2.LINE_8)
                br_m = br_m_u8 > 0
                exposed_br = br_m & (~body) & (~isl) & (~occ_above)
                exposed_px = int(exposed_br.sum())
                exposed_span_mm = float(exposed_px) / max(float(bridge_px) * float(ppm), 1e-6)
                exposed_struct_br = br_m & (~body) & (~isl) & (~occ_above_struct)
                exposed_struct_span_mm = float(exposed_struct_br.sum()) / max(float(bridge_px) * float(ppm), 1e-6)
                if glow_protect_mask is not None and glow_protect_mask.shape == mk.shape:
                    crosses_glow = bool((exposed_br & glow_protect_mask).any())
                rad = max(1, bridge_px // 2)
                cv2.circle(br_m_u8, (ix, iy), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
                cv2.circle(br_m_u8, (bx, by), rad, color=1, thickness=-1, lineType=cv2.LINE_8)
                direct_br = br_m_u8 > 0
                # Large foreground object sitting just above the bottom frame ledge (<= 6 mm straight down,
                # e.g. a sitting cat near the bottom edge) grounds cleanly onto the bottom rim without splitting a duplicate mat.
                if is_framed and isl_area_mm2 >= 80.0 and by > iy and iy >= int(round(0.75 * mk.shape[0])) and exposed_span_mm <= 6.0:
                    ground_anchor_ok = True

        # Guard framed structural layers (e.g. upper pine boughs) against shooting > 8 mm bridges across open sky
        # or hairline bridges behind thin FLAT_GLUE ribbons to a disconnected central ornament piece: separate onto
        # a clean FLAT_GLUE backing piece (or prune cleanly) instead of drawing a diagonal sky wire!
        is_long_sky_jump = bool(
            is_framed
            and k >= 1
            and dist_to_body_mm > _MAX_FRAME_SKY_BRIDGE_MM
            and exposed_struct_span_mm > _MAX_FRAME_SKY_BRIDGE_MM
            and not ground_anchor_ok
        )
        if is_long_sky_jump:
            hidden_br = (
                _route_hidden_corridor_bridge(
                    body, isl, occ_above_struct, bridge_px, min_corridor_px=bridge_px
                )
                if occ_above_struct.any()
                else None
            )
            if hidden_br is not None:
                body = body | isl | hidden_br
                hidden_bridges += 1
                body_pts = _boundary_yx(body)
                body_tree = cKDTree(body_pts) if len(body_pts) > 0 else None
                continue
            if allow_multipiece_applique:
                isl_own = (isl & z_own_k_full) if z_own_k_full is not None else isl
                own_area_mm2 = float(isl_own.sum()) / max(ppm * ppm, 1e-6)
                if own_area_mm2 >= 4.5 or isl_is_hero:
                    cand_piece = isl if (isl_is_hero or float(isl_own.sum()) >= 0.70 * max(1.0, float(isl.sum()))) else isl_own
                    if (
                        float(cand_piece.sum()) / max(ppm * ppm, 1e-6) >= _MIN_APPLIQUE_AREA_MM2
                        and _max_inscribed_width_mm(cand_piece, ppm) >= _MIN_APPLIQUE_WIDTH_MM
                    ):
                        detached_applique |= cand_piece
                        continue
            dropped += 1
            dropped_orphans.append(isl)
            continue

        if exposed_span_mm > 2.2 and not ground_anchor_ok:
            min_corr = max(3, int(round(1.6 * ppm))) if dist_to_body_mm > 5.0 else 0
            hidden_br = _route_hidden_corridor_bridge(body, isl, occ_above, bridge_px, min_corridor_px=min_corr)
            if hidden_br is not None:
                body = body | isl | hidden_br
                hidden_bridges += 1
                body_pts = _boundary_yx(body)
                body_tree = cKDTree(body_pts) if len(body_pts) > 0 else None
                continue
            if allow_multipiece_applique:
                isl_own = (isl & z_own_k_full) if z_own_k_full is not None else isl
                own_area_mm2 = float(isl_own.sum()) / max(ppm * ppm, 1e-6)
                if own_area_mm2 >= 4.5 or isl_is_hero:
                    cand_piece = isl if (isl_is_hero or float(isl_own.sum()) >= 0.70 * max(1.0, float(isl.sum()))) else isl_own
                    if (
                        float(cand_piece.sum()) / max(ppm * ppm, 1e-6) >= _MIN_APPLIQUE_AREA_MM2
                        and _max_inscribed_width_mm(cand_piece, ppm) >= _MIN_APPLIQUE_WIDTH_MM
                    ):
                        detached_applique |= cand_piece
                        continue
                if own_area_mm2 < 4.5:
                    dropped += 1
                    dropped_orphans.append(isl)
                    continue
            # Unconditionally ban long (> 6.0 mm) exposed bridges and small isolated sky/cloud/glow/beach-crossing specks
            # (never drop a declared focal hero <= 6.0 mm away due to crosses_glow or mid-layer index!).
            # Also on framed terrain/water sheets (k >= 2), ban non-hero exposed sky-crossing bridges > 2.2 mm!
            if (
                exposed_span_mm > 6.0
                or isl_area_mm2 < 40.0
                or ((not isl_is_hero) and is_framed and k >= 2 and exposed_struct_span_mm > 2.2 and isl_area_mm2 < 220.0)
                or ((not isl_is_hero) and isl_area_mm2 < 140.0 and ((1 <= k <= 2) or (not is_framed) or crosses_glow))
            ):
                if (
                    not is_framed
                    and not allow_multipiece_applique
                    and isl_area_mm2 >= 25.0
                    and _try_absorb_diecut_island_lower(
                        isl, k, masks, pal_lab, is_applique, occ_above, ppm, max_de=35.0
                    )
                ):
                    promoted += 1
                    continue
                dropped += 1
                if not isl_is_hero:
                    dropped_orphans.append(isl)
                continue

        if dist_to_body_mm > 6.0 and direct_br is not None:
            # Weld long occluded-path bridges directly to body so Prim MST never swaps in an uncovered diagonal span.
            body = body | isl | direct_br
            hidden_bridges += 1
            body_pts = _boundary_yx(body)
            body_tree = cKDTree(body_pts) if len(body_pts) > 0 else None
        else:
            to_bridge.append(isl)

    avoid_hero_bridge = eff_glow_prot
    if k >= 2 and z_struct_full is not None and z_struct_full.shape == mk.shape and hero_mask_k.any():
        # Penalize bridging across contrasting lower hero layers (e.g. ivory V-nose/bumper under teal van body)
        contrast_low = np.zeros_like(mk, dtype=bool)
        for d_c in range(1, k):
            if float(np.linalg.norm(pal_lab[k] - pal_lab[d_c])) >= 22.0:
                contrast_low |= (z_struct_full == d_c)
        contrast_low &= hero_mask_k
        if contrast_low.any():
            avoid_hero_bridge = contrast_low if avoid_hero_bridge is None else (avoid_hero_bridge | contrast_low)

    body, bridges = _weld_mst_bridges(
        body, to_bridge, bridge_px, avoid_mask=avoid_hero_bridge, valid_env=valid_in_full
    )
    bridges += hidden_bridges
    body = _close_micro_pinholes(
        body,
        ppm,
        glow_protect_mask=eff_glow_prot,
        contrast_protect_mask=avoid_hero_bridge,
        non_glow_pinhole_mm2=non_glow_pin_lim,
        true_aperture_mask=true_aperture_mask,
    )

    n_chk, chk_lbls, chk_stats, _ = cv2.connectedComponentsWithStats(body.astype(np.uint8), connectivity=8)
    if n_chk > 2:
        keep_c = 1 + int(np.argmax([int(chk_stats[c, cv2.CC_STAT_AREA]) for c in range(1, n_chk)]))
        rem_isls = [chk_lbls == c for c in range(1, n_chk) if c != keep_c]
        body, extra_b = _weld_mst_bridges(
            chk_lbls == keep_c, rem_isls, bridge_px, avoid_mask=avoid_hero_bridge, valid_env=valid_in_full
        )
        bridges += extra_b

    masks[k] = body
    if reassign_orphans and dropped_orphans and z_struct_full is not None and k >= 2:
        _reassign_dropped_orphans_to_adjacent_lower(
            dropped_orphans,
            k,
            masks,
            pal_lab,
            is_applique,
            is_centered_hero,
            occ_above,
            z_struct_full,
            valid_in_full,
            border_ring,
        )
    return bridges, promoted, dropped, (detached_applique if detached_applique.any() else None)


def _in_frame_corner_deadzone(cx: float, cy: float, w: int, h: int, frame_shape: Optional[str]) -> bool:
    """Return True when (cx, cy) sits strictly in the clipped mat corner spandrels of an arch/oval/scalloped frame."""
    sh = str(frame_shape or "").strip().lower()
    if sh not in ("arch", "oval", "scalloped") or w <= 0 or h <= 0:
        return False
    nx = (float(cx) - 0.5 * float(w)) / max(0.5 * float(w), 1e-6)
    ny = (float(cy) - 0.5 * float(h)) / max(0.5 * float(h), 1e-6)
    if sh == "arch":
        return ny < -0.25 and (nx * nx + ((ny + 0.25) / 0.75) ** 2) > 1.05
    return (nx * nx + ny * ny) > 0.96


def _comp_solidity_u8(mask_u8: np.ndarray) -> float:
    cnts, _ = cv2.findContours((mask_u8 > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 1.0
    pts = np.vstack(cnts) if len(cnts) > 1 else cnts[0]
    hull_a = float(cv2.contourArea(cv2.convexHull(pts)))
    if hull_a <= 1.0:
        return 1.0
    return float(cv2.countNonZero(mask_u8)) / hull_a


def _reinforce_spoked_applique_piece(comp_b: np.ndarray, ppm_f: float, target_w_mm: float = 1.28) -> np.ndarray:
    """Gently widen ONLY genuinely sub-target thin snowflake/ribbon arms without bloating crisp snowflakes into hexagons."""
    cur = (comp_b > 0).astype(np.uint8)
    orig_sol = _comp_solidity_u8(cur)
    max_sol = min(0.64, max(orig_sol + 0.14, 0.50)) if orig_sol <= 0.65 else (orig_sol + 0.08)
    r_px = 0.50 * float(target_w_mm) * max(float(ppm_f), 1e-6)
    for _ in range(2):
        dt = cv2.distanceTransform(np.pad(cur, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
        thick_core = cv2.dilate((dt >= r_px).astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
        thin = (cur > 0) & (dt < r_px) & (~thick_core)
        if not thin.any():
            break
        cand = cur | ((cv2.dilate(thin.astype(np.uint8), _K3) > 0).astype(np.uint8))
        if _comp_solidity_u8(cand) > max_sol:
            break
        cur = cand
    return cur > 0


def _extract_applique_pieces(
    mask_bool: np.ndarray,
    ppm_f: float,
    *,
    glow_protect_mask: Optional[np.ndarray],
    is_framed: bool,
    frame_shape: Optional[str],
    min_area_mm2: float,
    min_width_mm: float,
    allow_spoked_thin: bool = False,
) -> List[Tuple[np.ndarray, Dict[str, Any]]]:
    """Collect cuttable applique components with per-piece geometry records."""
    h, w = mask_bool.shape[:2]
    margin_px = 8.0 * ppm_f
    n_cc, lbls, stats, centroids = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    kept: List[Tuple[np.ndarray, Dict[str, Any]]] = []
    for cid in range(1, n_cc):
        comp = lbls == cid
        area_mm2 = float(stats[cid, cv2.CC_STAT_AREA]) / (ppm_f * ppm_f)
        if area_mm2 < min_area_mm2:
            continue
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
        if is_framed and area_mm2 < 45.0:
            bezel_clip_px = 10.5 * ppm_f if area_mm2 < 32.0 else margin_px
            if cx < bezel_clip_px or cx > (float(w) - bezel_clip_px) or cy < bezel_clip_px or cy > (float(h) - bezel_clip_px):
                continue
        if is_framed and area_mm2 < 35.0 and _in_frame_corner_deadzone(cx, cy, w, h, frame_shape):
            continue
        max_w_mm = _max_inscribed_width_mm(comp, ppm_f)
        bw_c = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh_c = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if is_framed and bw_c >= int(0.84 * float(w)) and bh_c >= int(0.84 * float(h)):
            cy0_m, cy1_m = int(0.25 * float(h)), max(int(0.25 * float(h)) + 1, int(0.75 * float(h)))
            cx0_m, cx1_m = int(0.25 * float(w)), max(int(0.25 * float(w)) + 1, int(0.75 * float(w)))
            center_fill = float(comp[cy0_m:cy1_m, cx0_m:cx1_m].mean())
            if center_fill < 0.22:
                # Drop redundant hollow outer border-frame wrapper on framed multipiece applique layers
                continue
        sol_c = _comp_solidity_u8(comp.astype(np.uint8)) if allow_spoked_thin else 1.0
        is_spoked_or_ribbon = bool(
            allow_spoked_thin
            and (
                (area_mm2 >= 4.5 and max_w_mm >= 1.02 and (sol_c <= 0.65 or (bh_c >= 2.2 * max(bw_c, 1) and area_mm2 >= 8.0)))
                or (is_framed and area_mm2 >= 18.0 and max_w_mm >= 0.85 and sol_c <= 0.64)
            )
        )
        if max_w_mm < (0.85 if (is_spoked_or_ribbon and is_framed and area_mm2 >= 18.0) else (1.02 if is_spoked_or_ribbon else min_width_mm)):
            continue
        if is_spoked_or_ribbon and max_w_mm < 1.32:
            comp = _reinforce_spoked_applique_piece(comp, ppm_f, target_w_mm=1.32)
            max_w_mm = _max_inscribed_width_mm(comp, ppm_f)
            area_mm2 = float(comp.sum()) / (ppm_f * ppm_f)
        is_concave_motif = is_spoked_or_ribbon or (area_mm2 <= 500.0 and _comp_solidity_u8(comp.astype(np.uint8)) <= 0.82)
        if is_concave_motif:
            # Fill only enclosed sub-1.0 mm^2 interior pinholes — NEVER run exterior MORPH_CLOSE across star/snowflake/holly V-notches!
            holes_cm = binary_fill_holes(comp) & (~comp)
            if holes_cm.any():
                clean_comp = comp.copy()
                nh_c, hlbl_c, hst_c, _ = cv2.connectedComponentsWithStats(holes_cm.astype(np.uint8), connectivity=8)
                for h_i in range(1, nh_c):
                    if float(hst_c[h_i, cv2.CC_STAT_AREA]) / max(ppm_f * ppm_f, 1e-6) < 1.0:
                        clean_comp |= (hlbl_c == h_i)
            else:
                clean_comp = comp
        else:
            clean_comp = _close_micro_pinholes(comp, ppm_f, glow_protect_mask=glow_protect_mask)
        kept.append((
            clean_comp,
            {
                "piece_idx": 0,
                "area_mm2": round(area_mm2, 2),
                "max_width_mm": round(max_w_mm, 2),
                "solidity": round(sol_c, 3),
                "centroid_px": [round(cx, 1), round(cy, 1)],
                "centroid_mm": [round(cx / ppm_f, 2), round(cy / ppm_f, 2)],
                "bbox_px": [int(stats[cid, f]) for f in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)],
            },
        ))
    kept.sort(key=lambda item: -item[1]["area_mm2"])
    return kept


def _extract_declared_hero_boxes_by_z(
    plan: Optional[Dict[str, Any]],
    peeler_used: Optional[Dict[str, Any]],
    full_h: int,
    full_w: int,
    pad_px: int,
    *,
    src_hw: Optional[Tuple[int, int]] = None,
) -> Dict[int, List[Tuple[int, int, int, int]]]:
    """Project declared focal hero bounding boxes by target_z_idx into full padded canvas coordinates."""
    in_h = max(1, int(full_h) - 2 * int(pad_px))
    in_w = max(1, int(full_w) - 2 * int(pad_px))
    by_z: Dict[int, List[Tuple[int, int, int, int]]] = {}

    def _to_full(raw_box: Sequence[Any], ref_hw: Optional[Tuple[int, int]], is_norm_1000: bool) -> Optional[Tuple[int, int, int, int]]:
        if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
            return None
        try:
            y0, x0, y1, x1 = [float(v) for v in raw_box]
        except (TypeError, ValueError):
            return None
        if not all(math.isfinite(v) for v in (y0, x0, y1, x1)):
            return None
        if y1 < y0:
            y0, y1 = y1, y0
        if x1 < x0:
            x0, x1 = x1, x0
        if is_norm_1000:
            iy0 = int(round(y0 * float(in_h) / 1000.0))
            ix0 = int(round(x0 * float(in_w) / 1000.0))
            iy1 = int(round(y1 * float(in_h) / 1000.0))
            ix1 = int(round(x1 * float(in_w) / 1000.0))
        else:
            if ref_hw is not None and ref_hw[0] > 0 and ref_hw[1] > 0:
                sy = float(in_h) / float(ref_hw[0])
                sx = float(in_w) / float(ref_hw[1])
            elif y1 > float(in_h) + 1.5 or x1 > float(in_w) + 1.5:
                sc = float(max(in_h, in_w)) / max(1024.0, y1, x1)
                sy = sx = sc
            else:
                sy = sx = 1.0
            iy0 = int(round(y0 * sy))
            ix0 = int(round(x0 * sx))
            iy1 = int(round(y1 * sy))
            ix1 = int(round(x1 * sx))
        fy0 = max(0, min(full_h - 1, pad_px + iy0))
        fx0 = max(0, min(full_w - 1, pad_px + ix0))
        fy1 = max(fy0 + 1, min(full_h, pad_px + iy1))
        fx1 = max(fx0 + 1, min(full_w, pad_px + ix1))
        if (fy1 - fy0) < 4 or (fx1 - fx0) < 4:
            return None
        return fy0, fx0, fy1, fx1

    def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        iy0 = max(a[0], b[0])
        ix0 = max(a[1], b[1])
        iy1 = min(a[2], b[2])
        ix1 = min(a[3], b[3])
        if iy1 <= iy0 or ix1 <= ix0:
            return 0.0
        inter = float((iy1 - iy0) * (ix1 - ix0))
        ua = float((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])) - inter
        return inter / max(1.0, ua)

    def _consume(summaries: Sequence[Any], ref_hw: Optional[Tuple[int, int]]) -> None:
        in_area = float(max(1, in_h * in_w))
        existing_all = [box for boxes in by_z.values() for box in boxes]
        for hs in summaries:
            if not isinstance(hs, dict) or hs.get("target_z_idx") is None:
                continue
            if bool(hs.get("is_backdrop", False)):
                continue
            try:
                tz = int(hs["target_z_idx"])
            except (TypeError, ValueError):
                continue
            fb = None
            if hs.get("bbox_1000") is not None:
                fb = _to_full(hs["bbox_1000"], ref_hw, is_norm_1000=True)
            if fb is None and hs.get("bbox_px") is not None:
                fb = _to_full(hs["bbox_px"], ref_hw, is_norm_1000=False)
            if fb is not None:
                # Skip full-frame backdrop boxes covering >=72% of interior area
                if float((fb[2] - fb[0]) * (fb[3] - fb[1])) / in_area >= 0.72:
                    continue
                if any(_box_iou(fb, ex) >= 0.45 for ex in existing_all):
                    continue
                by_z.setdefault(tz, []).append(fb)
                existing_all.append(fb)

    meta_sources: List[Dict[str, Any]] = []
    if isinstance(plan, dict):
        if isinstance(plan.get("peeler_meta"), dict):
            meta_sources.append(plan["peeler_meta"])
        raw_inner = plan.get("raw_plan")
        if isinstance(raw_inner, dict) and isinstance(raw_inner.get("peeler_meta"), dict):
            meta_sources.append(raw_inner["peeler_meta"])
        if isinstance(plan.get("focal_heroes"), list) and plan["focal_heroes"]:
            meta_sources.append({"hero_summaries": plan["focal_heroes"], "image_hw": plan.get("image_hw")})
        if isinstance(raw_inner, dict) and isinstance(raw_inner.get("focal_heroes"), list) and raw_inner["focal_heroes"]:
            meta_sources.append({"hero_summaries": raw_inner["focal_heroes"], "image_hw": raw_inner.get("image_hw")})
    if isinstance(peeler_used, dict):
        if isinstance(peeler_used.get("peeler_meta"), dict):
            meta_sources.append(peeler_used["peeler_meta"])
        if isinstance(peeler_used.get("focal_heroes"), list) and peeler_used["focal_heroes"]:
            zm = peeler_used.get("z_map")
            z_hw = list(zm.shape[:2]) if isinstance(zm, np.ndarray) and zm.ndim == 2 else None
            meta_sources.append({"hero_summaries": peeler_used["focal_heroes"], "image_hw": z_hw})

    for ms in meta_sources:
        hs_list = ms.get("hero_summaries")
        if not isinstance(hs_list, list) or not hs_list:
            continue
        rhw = src_hw
        raw_hw = ms.get("image_hw")
        if isinstance(raw_hw, (list, tuple)) and len(raw_hw) == 2:
            try:
                if int(raw_hw[0]) > 0 and int(raw_hw[1]) > 0:
                    rhw = (int(raw_hw[0]), int(raw_hw[1]))
            except (TypeError, ValueError):
                pass
        _consume(hs_list, rhw)
    return by_z


def _has_local_dn_symmetry(comp_b: np.ndarray, min_iou: float = 0.78) -> bool:
    """Detect whether a single local CC exhibits rotational D_n symmetry around its own local centroid."""
    ys, xs = np.nonzero(comp_b)
    if len(ys) < 36:
        return False
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    bh, bw = y1 - y0, x1 - x0
    if bh < 10 or bw < 10:
        return False
    pad = max(3, int(round(0.12 * max(bh, bw))))
    ry0, rx0 = max(0, y0 - pad), max(0, x0 - pad)
    ry1, rx1 = min(comp_b.shape[0], y1 + pad), min(comp_b.shape[1], x1 + pad)
    sub = comp_b[ry0:ry1, rx0:rx1].astype(np.uint8)
    cx, cy = 0.5 * float(sub.shape[1] - 1), 0.5 * float(sub.shape[0] - 1)
    sh, sw = sub.shape[:2]
    for n_fold in (8, 6, 5, 4):
        ang = 360.0 / float(n_fold)
        mat = cv2.getRotationMatrix2D((cx, cy), ang, 1.0)
        rot = cv2.warpAffine(sub, mat, (sw, sh), flags=cv2.INTER_NEAREST) > 0
        inter = int(((sub > 0) & rot).sum())
        uni = int(((sub > 0) | rot).sum())
        if uni > 0 and (float(inter) / float(uni)) >= float(min_iou):
            return True
    return False


def _filter_applique_sheet(
    mask_bool: np.ndarray,
    ppm: float,
    *,
    glow_protect_mask: Optional[np.ndarray] = None,
    is_framed: bool = False,
    frame_shape: Optional[str] = None,
    w_mm: float = 127.0,
    h_mm: float = 177.8,
    plane_z_idx: Optional[int] = None,
    hero_boxes_by_z: Optional[Dict[int, List[Tuple[int, int, int, int]]]] = None,
    extra_own_hero_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    max_pieces: int = _MAX_APPLIQUE_PIECES,
    lab_full: Optional[np.ndarray] = None,
    own_lab: Optional[np.ndarray] = None,
    hero_labs_by_z: Optional[Dict[int, np.ndarray]] = None,
    valid_in_full: Optional[np.ndarray] = None,
    occ_above_mask: Optional[np.ndarray] = None,
    is_amodal_assembly: bool = False,
    true_aperture_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Filter opt-in multi-piece applique layer to sturdy pieces, keeping hero accents crisp with fair per-hero quotas."""
    ppm_f = max(float(ppm), 1e-6)
    base_cap = max(1, int(max_pieces))
    h, w = mask_bool.shape[:2]
    canvas_px = float(max(1, h * w))
    eff_glow_prot = glow_protect_mask
    if true_aperture_mask is not None and true_aperture_mask.shape == (h, w) and true_aperture_mask.any():
        eff_glow_prot = true_aperture_mask if eff_glow_prot is None else (eff_glow_prot | true_aperture_mask)
    occ_m = occ_above_mask if (occ_above_mask is not None and occ_above_mask.shape == (h, w)) else None

    # Build declared hero bbox union for gentler Stage 1 hero opening (0.38 mm vs 0.60 mm outside heroes)
    all_decl_boxes: List[Tuple[int, int, int, int]] = []
    seen_decl: set[Tuple[int, int, int, int]] = set()
    for box_seq in (list((hero_boxes_by_z or {}).values()) + ([list(extra_own_hero_boxes)] if extra_own_hero_boxes else [])):
        for y0, x0, y1, x1 in box_seq:
            ry0, ry1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
            rx0, rx1 = max(0, min(w, int(x0))), max(0, min(w, int(x1)))
            if ry1 > ry0 and rx1 > rx0 and (float((ry1 - ry0) * (rx1 - rx0)) / canvas_px) < 0.55:
                key = (ry0, rx0, ry1, rx1)
                if key not in seen_decl:
                    seen_decl.add(key)
                    all_decl_boxes.append(key)

    hero_open_zone = np.zeros((h, w), dtype=bool)
    for ry0, rx0, ry1, rx1 in all_decl_boxes:
        hero_open_zone[ry0:ry1, rx0:rx1] = True

    kept = _extract_applique_pieces(
        mask_bool,
        ppm_f,
        glow_protect_mask=eff_glow_prot,
        is_framed=is_framed,
        frame_shape=frame_shape,
        min_area_mm2=(2.3 if hero_open_zone.any() else (3.8 if is_framed else _MIN_APPLIQUE_AREA_MM2)),
        min_width_mm=(1.22 if hero_open_zone.any() else _MIN_APPLIQUE_WIDTH_MM),
        allow_spoked_thin=bool(is_framed or hero_open_zone.any()),
    )
    # Outside hero zones, keep strict standard applique floors (plus crisp spoked snowflakes/stars/ribbons >=12mm2)
    # and drop non-hero arch/oval corner spandrels
    if hero_open_zone.any() and kept:
        kept = [
            (comp, meta)
            for comp, meta in kept
            if (comp & hero_open_zone).any()
            or (
                (
                    (float(meta["area_mm2"]) >= _MIN_APPLIQUE_AREA_MM2 and float(meta["max_width_mm"]) >= _MIN_APPLIQUE_WIDTH_MM)
                    or (
                        is_framed
                        and float(meta.get("solidity", 1.0)) <= 0.64
                        and float(meta["area_mm2"]) >= 12.0
                        and float(meta["max_width_mm"]) >= 1.08
                    )
                )
                and not (
                    is_framed
                    and _in_frame_corner_deadzone(
                        float(meta["centroid_px"][0]), float(meta["centroid_px"][1]), w, h, frame_shape
                    )
                )
            )
        ]

    # Count distinct active declared heroes overlapping this applique layer so multi-hero accent sheets
    # (>= 3 active heroes, e.g. 3 baubles + bows or Nutcracker + Poinsettias + Presents) never starve any hero!
    active_hero_count = 0
    if all_decl_boxes and kept:
        for ry0, rx0, ry1, rx1 in all_decl_boxes:
            if any(int(comp[ry0:ry1, rx0:rx1].sum()) >= max(12, int(round(0.08 * float(comp.sum())))) for comp, _ in kept):
                active_hero_count += 1
    max_cap = min(14, max(base_cap, 2 * active_hero_count + 4)) if active_hero_count >= 3 else base_cap
    if is_framed and kept:
        spoked_cnt = sum(
            1 for _, mt in kept
            if 0.20 <= float(mt.get("solidity", 1.0)) <= 0.65 and float(mt.get("area_mm2", 0.0)) >= 12.0
        )
        if spoked_cnt >= 2:
            max_cap = min(14, max(max_cap, active_hero_count + spoked_cnt + 4, 10))

    out = np.zeros_like(mask_bool, dtype=bool)
    for comp, _ in kept:
        out |= comp

    # Anti-micro-lace shatter guard: use gentler 0.38 mm opening radius inside declared hero bboxes
    # (preventing Stage 1 from melting ornament caps/snowflakes/bows) and 0.60 mm outside hero zones.
    r_open = max(1, int(round(_APPLIQUE_BLADE_OPEN_R_MM * ppm_f)))
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open + 1, 2 * r_open + 1))
    r_open_hero = max(1, int(round(_HERO_APPLIQUE_BLADE_OPEN_R_MM * ppm_f)))
    k_open_hero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_open_hero + 1, 2 * r_open_hero + 1))
    protect_mh = np.zeros_like(mask_bool, dtype=bool)

    def _hero_aware_open(mask_b: np.ndarray) -> np.ndarray:
        op_bg = cv2.morphologyEx(mask_b.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
        if not hero_open_zone.any():
            return op_bg
        op_h = cv2.morphologyEx(mask_b.astype(np.uint8), cv2.MORPH_OPEN, k_open_hero) > 0
        return np.where(hero_open_zone, op_h, op_bg)

    if out.any():
        # Preserve intact multi-hole patterned hero appliques AND crisp spoked star/snowflake/ribbon appliques
        # without shattering thin geometric spokes via MORPH_OPEN!
        multi_hole_heroes = [
            comp for comp, meta in kept
            if (
                (comp & hero_open_zone).any()
                and int(cv2.connectedComponents((binary_fill_holes(comp) & (~comp)).astype(np.uint8), connectivity=8)[0] - 1) >= 2
            )
            or (
                is_framed
                and 0.16 <= float(meta.get("solidity", 1.0)) <= 0.65
                and float(meta.get("area_mm2", 0.0)) >= 5.0
            )
            or (
                float(meta.get("area_mm2", 0.0)) >= 10.0
                and _has_local_dn_symmetry(comp, min_iou=0.78)
            )
        ]
        if multi_hole_heroes:
            for mh in multi_hole_heroes:
                protect_mh |= mh
            opened = np.where(protect_mh, out, _hero_aware_open(out))
        else:
            opened = _hero_aware_open(out)
        n_open_cc = max(0, int(cv2.connectedComponents(opened.astype(np.uint8), connectivity=8)[0]) - 1)
        if n_open_cc > len(kept) + 4 or len(kept) > max_cap or n_open_cc > max_cap:
            opened_kept = _extract_applique_pieces(
                opened,
                ppm_f,
                glow_protect_mask=eff_glow_prot,
                is_framed=is_framed,
                frame_shape=frame_shape,
                min_area_mm2=(5.0 if (hero_open_zone.any() or is_framed) else _MIN_APPLIQUE_AREA_MM2),
                min_width_mm=(1.35 if hero_open_zone.any() else _MIN_APPLIQUE_WIDTH_MM),
                allow_spoked_thin=bool(is_framed or hero_open_zone.any()),
            )
            if hero_open_zone.any() and opened_kept:
                opened_kept = [
                    (comp, meta)
                    for comp, meta in opened_kept
                    if (comp & hero_open_zone).any()
                    or (float(meta["area_mm2"]) >= _MIN_APPLIQUE_AREA_MM2 and float(meta["max_width_mm"]) >= _MIN_APPLIQUE_WIDTH_MM)
                    or (
                        is_framed
                        and float(meta.get("solidity", 1.0)) <= 0.64
                        and float(meta["area_mm2"]) >= 12.0
                        and float(meta["max_width_mm"]) >= 1.08
                    )
                ]
            if opened_kept:
                kept = opened_kept

    # Unified strict applique hygiene: mat-area-scaled non-hero confetti floor (65 mm^2 -> 25 mm^2 on 4" compact),
    # color-verified cross-hero accent preservation, fair per-hero piece reservation, and piece cap.
    if kept:
        mat_area_mm2 = max(100.0, float(w_mm) * float(h_mm))
        scale = min(1.0, max(0.25, mat_area_mm2 / _STD_MAT_AREA_MM2))
        non_hero_floor = max(_MIN_COMPACT_NON_HERO_FLOOR_MM2, _NON_HERO_APPLIQUE_FLOOR_MM2 * scale)
        cross_hero_stray_lim = max(20.0, _CROSS_HERO_STRAY_MAX_MM2 * scale)
        hero_floor = max(6.0, 12.0 * scale) if all_decl_boxes else max(_MIN_APPLIQUE_AREA_MM2, _HERO_APPLIQUE_FLOOR_MM2 * scale)
        fallback_floor = max(20.0, 32.0 * scale)

        own_hero_mask = np.zeros((h, w), dtype=bool)
        other_hero_mask = np.zeros((h, w), dtype=bool)
        other_hero_masks_by_z: Dict[int, np.ndarray] = {}
        compact_lower_hero_mask = np.zeros((h, w), dtype=bool)
        for y0, x0, y1, x1 in (extra_own_hero_boxes or ()):
            ry0, ry1 = max(0, min(h, int(y0))), max(0, min(h, int(y1)))
            rx0, rx1 = max(0, min(w, int(x0))), max(0, min(w, int(x1)))
            if ry1 > ry0 and rx1 > rx0:
                own_hero_mask[ry0:ry1, rx0:rx1] = True
        if hero_boxes_by_z:
            for hz, boxes in hero_boxes_by_z.items():
                for y0, x0, y1, x1 in boxes:
                    ry0, ry1 = max(0, min(h, y0)), max(0, min(h, y1))
                    rx0, rx1 = max(0, min(w, x0)), max(0, min(w, x1))
                    if ry1 <= ry0 or rx1 <= rx0:
                        continue
                    box_frac = float((ry1 - ry0) * (rx1 - rx0)) / canvas_px
                    if plane_z_idx is not None and int(hz) == int(plane_z_idx):
                        own_hero_mask[ry0:ry1, rx0:rx1] = True
                    elif box_frac < 0.45:
                        other_hero_mask[ry0:ry1, rx0:rx1] = True
                        if int(hz) not in other_hero_masks_by_z:
                            other_hero_masks_by_z[int(hz)] = np.zeros((h, w), dtype=bool)
                        other_hero_masks_by_z[int(hz)][ry0:ry1, rx0:rx1] = True
                        if plane_z_idx is not None and int(hz) < int(plane_z_idx):
                            compact_lower_hero_mask[ry0:ry1, rx0:rx1] = True

        has_own_hero = bool(own_hero_mask.any())
        has_other_hero = bool(other_hero_mask.any())
        allow_lower_boost = bool(
            (not has_own_hero)
            and plane_z_idx is not None
            and int(plane_z_idx) >= 2
            and compact_lower_hero_mask.any()
        )
        can_color_verify = (
            lab_full is not None
            and own_lab is not None
            and bool(hero_labs_by_z)
            and lab_full.shape[:2] == (h, w)
        )

        b_edge_px_all = max(3, int(round(4.0 * ppm_f)))
        tot_kept_mm2 = sum(float(m_k["area_mm2"]) for _, m_k in kept)
        edge_kept_mm2 = sum(
            float(m_k["area_mm2"])
            for _, m_k in kept
            if (
                int(m_k["bbox_px"][0]) <= b_edge_px_all
                or int(m_k["bbox_px"][1]) <= b_edge_px_all
                or (int(m_k["bbox_px"][0]) + int(m_k["bbox_px"][2])) >= (w - b_edge_px_all)
                or (int(m_k["bbox_px"][1]) + int(m_k["bbox_px"][3])) >= (h - b_edge_px_all)
            )
        )
        is_border_framing_sheet = bool(
            is_framed and tot_kept_mm2 >= 350.0 and (edge_kept_mm2 / max(tot_kept_mm2, 1e-6)) >= 0.72
        )

        ranked_primary: List[Tuple[int, float, np.ndarray, Dict[str, Any]]] = []
        ranked_fallback: List[Tuple[int, float, np.ndarray, Dict[str, Any]]] = []
        for comp, meta in kept:
            area_mm2 = float(meta["area_mm2"])
            max_w_mm = float(meta["max_width_mm"])
            solidity_m = float(meta.get("solidity", 1.0))
            is_sym_m = area_mm2 >= 10.0 and _has_local_dn_symmetry(comp, min_iou=0.78)
            is_spoked_sf = bool(
                (is_framed and 0.14 <= solidity_m <= 0.65 and area_mm2 >= 20.0 and max_w_mm >= 1.05)
                or is_sym_m
            )
            area_px = max(1, int(comp.sum()))
            occ_cov = (float((comp & occ_m).sum()) / float(area_px)) if occ_m is not None else 0.0
            min_ov = max(12, int(round(0.08 * float(area_px))))
            in_own = bool(has_own_hero and int((comp & own_hero_mask).sum()) >= min_ov)
            in_other = bool(has_other_hero and int((comp & other_hero_mask).sum()) >= min_ov)
            in_lower = bool(allow_lower_boost and int((comp & compact_lower_hero_mask).sum()) >= min_ov)

            if in_own:
                if area_mm2 >= hero_floor:
                    ranked_primary.append((2 if (area_mm2 >= 22.0 or is_spoked_sf) else 1, area_mm2, comp, meta))
                continue

            # Check whether a piece (>= 6 mm^2) inside ANOTHER hero's bbox is a genuine color-verified hero contrast
            # accent (e.g. cardinal golden beak, bauble caps, bows, ruby throat: mean_dE <= 20 & >= 10 dE closer to own swatch).
            if in_other:
                if is_amodal_assembly and occ_cov >= 0.35 and area_mm2 >= 6.0 and max_w_mm >= 1.22:
                    ranked_primary.append((2, area_mm2, comp, meta))
                    continue
                if area_mm2 < 3.8:
                    continue
                if can_color_verify:
                    # Evaluate color mismatch ONLY on visible pixels (~occ_above) so amodal occluded assembly
                    # pixels covered by upper parts are exempt from bleed-shard pruning!
                    vis_m = (comp & (~occ_m)) if occ_m is not None else comp
                    pix_m = (vis_m & valid_in_full) if (valid_in_full is not None and valid_in_full.shape == (h, w)) else vis_m
                    if int(pix_m.sum()) >= 10:
                        pix_lab = lab_full[pix_m]
                        mean_de_own = float(np.linalg.norm(pix_lab - own_lab[None, :], axis=1).mean())
                        ov_other_labs = [
                            hero_labs_by_z[ohz]
                            for ohz, omask in other_hero_masks_by_z.items()
                            if ohz in hero_labs_by_z and int((comp & omask).sum()) >= min_ov
                        ]
                        if ov_other_labs:
                            min_de_other = min(
                                float(np.linalg.norm(pix_lab - olab[None, :], axis=1).mean())
                                for olab in ov_other_labs
                            )
                            is_hi_eye = area_mm2 >= 2.3 and max_w_mm >= 1.22 and mean_de_own <= 22.0 and min_de_other >= (mean_de_own + 18.0)
                            if (area_mm2 >= 6.0 and mean_de_own <= 24.0 and min_de_other >= (mean_de_own + 8.0)) or is_hi_eye:
                                if is_hi_eye and area_mm2 < 6.4:
                                    # Gently rescue crisp facial details (e.g. Nutcracker eyes/brows >= 3.0 mm^2) so
                                    # downstream >= 6.4 mm^2 QualityGate promotion keeps them cleanly inside face/mask.
                                    env_e = (valid_in_full if (valid_in_full is not None and valid_in_full.shape == (h, w)) else np.ones((h, w), dtype=bool))
                                    env_e = env_e & other_hero_mask & (~(cv2.dilate((mask_bool & (~comp)).astype(np.uint8), _K3) > 0))
                                    dot_c = comp.astype(np.uint8)
                                    for _ in range(2):
                                        if (float(dot_c.sum()) / (ppm_f * ppm_f)) >= 6.4 and _max_inscribed_width_mm(dot_c > 0, ppm_f) >= 1.92:
                                            break
                                        nxt_c = (cv2.dilate(dot_c, _K3) > 0) & env_e
                                        if not np.any(nxt_c ^ (dot_c > 0)):
                                            break
                                        dot_c = nxt_c.astype(np.uint8)
                                    if (float(dot_c.sum()) / (ppm_f * ppm_f)) >= 4.2 and _max_inscribed_width_mm(dot_c > 0, ppm_f) >= 1.55:
                                        comp = dot_c > 0
                                        area_mm2 = float(comp.sum()) / (ppm_f * ppm_f)
                                        meta = dict(meta)
                                        meta["area_mm2"] = round(area_mm2, 2)
                                        meta["max_width_mm"] = round(_max_inscribed_width_mm(comp, ppm_f), 2)
                                ranked_primary.append((2 if (area_mm2 >= 22.0 or is_spoked_sf) else 1, area_mm2, comp, meta))
                                continue
                    elif is_amodal_assembly and occ_cov >= 0.20 and area_mm2 >= 6.0 and max_w_mm >= 1.22:
                        ranked_primary.append((2, area_mm2, comp, meta))
                        continue
                # Otherwise prune color-mismatched bleed shards (< 45 mm^2) intruding inside ANOTHER hero's bbox.
                if (not in_lower) and (not (is_amodal_assembly and occ_cov >= 0.20)) and area_mm2 < cross_hero_stray_lim:
                    continue

            if in_lower:
                if area_mm2 >= hero_floor:
                    ranked_primary.append((2 if (area_mm2 >= 22.0 or is_spoked_sf) else 1, area_mm2, comp, meta))
                continue
            if is_amodal_assembly and occ_cov >= 0.35 and area_mm2 >= 6.0 and max_w_mm >= 1.22:
                ranked_primary.append((2, area_mm2, comp, meta))
                continue
            # On framed shadowboxes with declared focal heroes or border-anchored framing masses (e.g. flank pines),
            # suppress small/irregular floating Rorschach shadow blotches outside hero boxes that don't anchor to the border.
            if is_framed and (has_own_hero or is_border_framing_sheet):
                bx0, by0, bw0, bh0 = [int(v) for v in meta["bbox_px"]]
                b_edge_px = max(3, int(round(4.0 * ppm_f)))
                touches_frame_edge = (
                    bx0 <= b_edge_px
                    or by0 <= b_edge_px
                    or (bx0 + bw0) >= (w - b_edge_px)
                    or (by0 + bh0) >= (h - b_edge_px)
                )
                if not touches_frame_edge:
                    solidity_f = float(meta.get("solidity", _comp_solidity_u8(comp.astype(np.uint8))))
                    # Keep crisp symmetric 5/6/8-pt stars & snowflakes (>= 14 mm^2) even when low solidity; suppress blobby cliff/forest blotches
                    is_crisp_star = (
                        is_sym_m
                        or (0.20 <= solidity_f <= 0.70 and area_mm2 >= 45.0 and max_w_mm >= 1.8 and not is_border_framing_sheet)
                        or (0.14 <= solidity_f <= 0.65 and area_mm2 >= 14.0 and max_w_mm >= 1.05 and (is_sym_m or not is_border_framing_sheet))
                    )
                    if (area_mm2 < 180.0 and not is_crisp_star) or solidity_f < 0.14:
                        continue
            if area_mm2 >= 55.0 and max_w_mm >= 2.2 and 0.20 <= float(meta.get("solidity", 1.0)) <= 0.72:
                # Prominent non-border star/accent motif (e.g. tree-topper star just above hero bbox): rank with tier 2 if spoked
                ranked_primary.append((2 if is_spoked_sf else 1, area_mm2, comp, meta))
            elif area_mm2 >= non_hero_floor and max_w_mm >= 2.2:
                ranked_primary.append((0, area_mm2, comp, meta))
            elif is_framed and 0.14 <= float(meta.get("solidity", 1.0)) <= 0.65 and area_mm2 >= 14.0 and max_w_mm >= 1.05:
                ranked_primary.append((2 if area_mm2 >= 20.0 else 1, area_mm2, comp, meta))
            elif area_mm2 >= fallback_floor and max_w_mm >= 2.2:
                ranked_fallback.append((0, area_mm2, comp, meta))

        pool = ranked_primary if ranked_primary else ranked_fallback
        pool.sort(key=lambda item: (item[0], item[1]), reverse=True)
        # Fair per-hero reservation: guarantee up to 2 piece slots per active declared hero bbox (and up to 3 framed spoked sky snowflakes/stars)!
        if len(all_decl_boxes) >= 2 and len(pool) > max_cap:
            picked_idxs: List[int] = []
            picked_set: set[int] = set()
            hero_cands: Dict[int, List[int]] = {}
            spoked_bg_cands: List[int] = []
            for pi, (_tier, _area, comp, _meta) in enumerate(pool):
                apx = max(1, int(comp.sum()))
                mov = max(12, int(round(0.08 * float(apx))))
                matched_h = False
                for hi, (ry0, rx0, ry1, rx1) in enumerate(all_decl_boxes):
                    if int(comp[ry0:ry1, rx0:rx1].sum()) >= mov:
                        hero_cands.setdefault(hi, []).append(pi)
                        matched_h = True
                if (not matched_h) and is_framed and 0.14 <= float(_meta.get("solidity", 1.0)) <= 0.65 and float(_meta.get("area_mm2", 0.0)) >= 20.0:
                    spoked_bg_cands.append(pi)
            for _round in range(3):
                for hi in sorted(hero_cands.keys()):
                    if len(picked_idxs) >= max_cap:
                        break
                    if _round == 2:
                        ry0, rx0, ry1, rx1 = all_decl_boxes[hi]
                        if float((ry1 - ry0) * (rx1 - rx0)) < 0.08 * canvas_px:
                            continue
                    for pi in hero_cands[hi]:
                        if pi not in picked_set:
                            picked_idxs.append(pi)
                            picked_set.add(pi)
                            break
                if _round == 0:
                    for pi in spoked_bg_cands[:3]:
                        if len(picked_idxs) >= max_cap:
                            break
                        if pi not in picked_set:
                            picked_idxs.append(pi)
                            picked_set.add(pi)
            for pi in range(len(pool)):
                if len(picked_idxs) >= max_cap:
                    break
                if pi not in picked_set:
                    picked_idxs.append(pi)
                    picked_set.add(pi)
            chosen = [pool[pi] for pi in picked_idxs]
        else:
            chosen = pool[:max_cap]
        kept = [(comp, meta) for _, _, comp, meta in chosen]

    out = np.zeros_like(mask_bool, dtype=bool)
    pieces: List[Dict[str, Any]] = []
    for idx, (comp, meta) in enumerate(kept):
        out |= comp
        meta["piece_idx"] = idx
        pieces.append(meta)

    # Hard post-opening safety check: ensure hero-aware drag-blade opening can never shatter spoked snowflakes or split past max_cap!
    if out.any() and len(pieces) > 0:
        opened_fin = np.where(protect_mh, out, _hero_aware_open(out)) if protect_mh.any() else _hero_aware_open(out)
        fin_open_kept = _extract_applique_pieces(
            opened_fin,
            ppm_f,
            glow_protect_mask=eff_glow_prot,
            is_framed=is_framed,
            frame_shape=frame_shape,
            min_area_mm2=(5.0 if (hero_open_zone.any() or is_framed) else _MIN_APPLIQUE_AREA_MM2),
            min_width_mm=(1.35 if hero_open_zone.any() else _MIN_APPLIQUE_WIDTH_MM),
            allow_spoked_thin=bool(is_framed or hero_open_zone.any()),
        )
        if len(fin_open_kept) > max_cap:
            fin_open_kept.sort(
                key=lambda item: (
                    1 if (item[0] & hero_open_zone).any() else 0,
                    1 if float(item[1].get("solidity", 1.0)) <= 0.65 else 0,
                    float(item[1].get("area_mm2", 0.0)),
                ),
                reverse=True,
            )
            fin_open_kept = fin_open_kept[:max_cap]
            out = np.zeros_like(mask_bool, dtype=bool)
            pieces = []
            for idx, (comp, meta) in enumerate(fin_open_kept):
                out |= comp
                meta["piece_idx"] = idx
                pieces.append(meta)
    if true_aperture_mask is not None and true_aperture_mask.shape == (h, w) and true_aperture_mask.any():
        out &= ~true_aperture_mask
    return out, pieces


def _maybe_reorder_diecut_cumulative_aperture(
    interior_rgb: np.ndarray,
    z_map: np.ndarray,
    dists_in: np.ndarray,
    fg_mask: np.ndarray,
    z_planes: List[Dict[str, Any]],
    colors: List[str],
    pal_lab: np.ndarray,
    ppm: float,
) -> Tuple[np.ndarray, List[Dict[str, Any]], List[str], np.ndarray, bool]:
    """Reorder frameless single-piece die-cuts into cumulative back-to-front aperture stacks when 1-CC pruning drops >35% of colors."""
    n_planes = len(z_planes)
    fg_area = int(fg_mask.sum())
    if n_planes < 3 or fg_area < 64:
        return z_map, z_planes, colors, pal_lab, False

    def _single_cc(mask_b: np.ndarray) -> np.ndarray:
        if not mask_b.any():
            return mask_b
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mask_b.astype(np.uint8), connectivity=8)
        if n_cc <= 2:
            return mask_b
        best = 1 + int(np.argmax([int(stats[c, cv2.CC_STAT_AREA]) for c in range(1, n_cc)]))
        return lbls == best

    # 1. Trigger only when at least one substantial plane z >= 1 loses > 35% of its pixels to single-CC pruning.
    max_plane_loss = 0.0
    for k in range(1, n_planes):
        own_k = (z_map == k) & fg_mask
        own_cnt = int(own_k.sum())
        if own_cnt < max(24, int(round(0.015 * fg_area))):
            continue
        top_cc = _single_cc((z_map >= k) & fg_mask)
        loss_k = 1.0 - float((own_k & top_cc).sum()) / float(own_cnt)
        if loss_k > max_plane_loss:
            max_plane_loss = loss_k
    if max_plane_loss <= 0.35:
        return z_map, z_planes, colors, pal_lab, False

    # Build AA-cleaned Lab-snapped depth map so thin stained-glass leadwork webs stay crisp without 1-px AA Swiss-cheese pinholes.
    bgr = cv2.cvtColor(interior_rgb, cv2.COLOR_RGB2BGR)
    sm_rgb = cv2.cvtColor(cv2.bilateralFilter(bgr, d=5, sigmaColor=20, sigmaSpace=3), cv2.COLOR_BGR2RGB)
    lab_sm = rgb_to_true_lab(sm_rgb).astype(np.float32)
    z_raw = np.argmin(np.linalg.norm(lab_sm[:, :, None, :] - pal_lab[None, None, :, :], axis=3), axis=2).astype(np.int32)
    z_raw = cv2.medianBlur(z_raw.astype(np.uint8), 3).astype(np.int32)
    speck_px = max(4, int(round(1.2 * max(float(ppm), 1.0) ** 2)))
    speck_m = np.zeros_like(fg_mask, dtype=bool)
    for k in range(n_planes):
        mk = ((z_raw == k) & fg_mask).astype(np.uint8)
        if not mk.any():
            continue
        nc_s, ls_s, st_s, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
        for cid in range(1, nc_s):
            if int(st_s[cid, cv2.CC_STAT_AREA]) < speck_px:
                speck_m |= (ls_s == cid)
    if speck_m.any() and (~speck_m & fg_mask).any():
        _, near = distance_transform_edt(speck_m | (~fg_mask), return_indices=True)
        z_raw = np.where(speck_m, z_raw[near[0], near[1]], z_raw)

    ys_fg, xs_fg = np.where(fg_mask)
    fg_h = max(1, int(ys_fg.max() - ys_fg.min() + 1))
    fg_w = max(1, int(xs_fg.max() - xs_fg.min() + 1))

    def _detect_leadwork_plane(z_src: np.ndarray) -> Optional[int]:
        best_k: Optional[int] = None
        best_sc = -1.0
        for k in range(n_planes):
            mk = (z_src == k) & fg_mask
            area_k = int(mk.sum())
            if area_k < int(round(0.10 * fg_area)):
                continue
            nc_k, l_k, st_k, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
            if nc_k <= 1:
                continue
            top_c = 1 + int(np.argmax([int(st_k[c, cv2.CC_STAT_AREA]) for c in range(1, nc_k)]))
            top_area = int(st_k[top_c, cv2.CC_STAT_AREA])
            top1_frac = float(top_area) / float(area_k)
            span_w = float(st_k[top_c, cv2.CC_STAT_WIDTH]) / float(fg_w)
            span_h = float(st_k[top_c, cv2.CC_STAT_HEIGHT]) / float(fg_h)
            if top1_frac < 0.65 or span_w < 0.65 or span_h < 0.65:
                continue
            cc_m = l_k == top_c
            holes = binary_fill_holes(cc_m) & (~cc_m) & fg_mask
            other_fg = (z_src != k) & fg_mask
            other_cnt = max(1, int(other_fg.sum()))
            enc_frac = float((holes & other_fg).sum()) / float(other_cnt)
            enc_planes = 0
            for j in range(n_planes):
                if j == k:
                    continue
                oj = (z_src == j) & fg_mask
                oj_cnt = int(oj.sum())
                if oj_cnt >= max(16, int(round(0.015 * fg_area))) and float((oj & holes).sum()) / float(oj_cnt) >= 0.20:
                    enc_planes += 1
            if enc_frac < 0.30 or enc_planes < 2:
                continue
            dark_bonus = 0.25 if float(pal_lab[k, 0]) <= 45.0 else 0.0
            sc = enc_frac + 0.15 * float(enc_planes) + 0.20 * top1_frac + dark_bonus
            if sc > best_sc:
                best_sc = sc
                best_k = k
        return best_k

    def _eval_candidate(z_src: np.ndarray, order: List[int]) -> Tuple[float, float, int, np.ndarray]:
        remap = np.empty(n_planes, dtype=np.int32)
        for new_i, old_i in enumerate(order):
            remap[old_i] = new_i
        z_ord = remap[z_src]
        top_z = np.zeros_like(z_ord)
        for new_k in range(1, n_planes):
            m_k = _single_cc((z_ord >= new_k) & fg_mask)
            top_z = np.where(m_k, new_k, top_z)
        acc = float((top_z == z_ord)[fg_mask].mean())
        surv = sum(
            1
            for new_k in range(n_planes)
            if int(((top_z == new_k) & fg_mask).sum()) >= max(20, int(round(0.015 * fg_area)))
        )
        # Reward placing larger, bolder color planes lower (smaller new_k) so intermediate cumulative
        # sheets L1..L_{n-2} punch fewer, larger, mat-peel-safe apertures instead of tiny repeated holes.
        bold_order_bonus = 0.0
        if n_planes > 1:
            weights = np.linspace(1.0, 0.0, n_planes, dtype=np.float64)
            fracs = np.array([float(((z_ord == new_k) & fg_mask).sum()) / float(fg_area) for new_k in range(n_planes)])
            bold_order_bonus = 0.08 * float(np.dot(weights, fracs))
        return acc + 0.08 * float(surv) + bold_order_bonus, acc, surv, z_ord

    base_order = list(range(n_planes))
    _, base_acc, base_surv, _ = _eval_candidate(z_map, base_order)

    # Do not reorder layered diorama die-cuts (explicit centered_foam_hero stack or luminous z=0 base_full)
    # via frag_back_order when no stained-glass leadwork grid exists (preserves back-to-front diorama depth & stars!).
    centered_hero_cnt = sum(
        1 for zp in z_planes[1:] if str(zp.get("anchor_mode", "")).strip().lower() == "centered_foam_hero"
    )
    z0_is_luminous_base = (
        str(z_planes[0].get("anchor_mode", "")).strip().lower() in ("base_full", "backed_window")
        and float(pal_lab[0, 0]) >= 75.0
    )
    allow_frag_reorder = not (centered_hero_cnt >= 2 or (z0_is_luminous_base and n_planes >= 4))

    candidates: List[Tuple[np.ndarray, List[int], bool]] = []
    for z_src in (z_raw, z_map):
        k_lead = _detect_leadwork_plane(z_src)
        if k_lead is not None:
            non_lead = [k for k in range(n_planes) if k != k_lead]
            desc_non_lead = sorted(non_lead, key=lambda k: (-int(((z_src == k) & fg_mask).sum()), k))
            candidates.append((z_src, desc_non_lead + [k_lead], True))
            candidates.append((z_src, non_lead + [k_lead], True))

        if not allow_frag_reorder:
            continue

        # General bilateral/nested ordering: put fragmented interior island planes lower (back, solid backing)
        # and contiguous enclosing body planes higher (front, punching negative apertures for bilateral islands).
        plane_stats: List[Tuple[int, float, float, int]] = []
        for k in range(n_planes):
            mk = (z_src == k) & fg_mask
            ak = int(mk.sum())
            if ak == 0:
                plane_stats.append((0, 0.0, 0.0, k))
                continue
            cc_k = _single_cc(mk)
            top1_f = float(cc_k.sum()) / float(ak)
            holes_k = binary_fill_holes(cc_k) & (~cc_k) & fg_mask
            enc_f = float((holes_k & (z_src != k)).sum()) / float(max(1, fg_area - ak))
            is_enclosing = 1 if (top1_f >= 0.65 and enc_f >= 0.15) else 0
            plane_stats.append((is_enclosing, top1_f, enc_f, k))
        frag_back_order = [
            item[3]
            for item in sorted(plane_stats, key=lambda t: (t[0], round(t[1], 2), t[2], -int(((z_src == t[3]) & fg_mask).sum())))
        ]
        if z0_is_luminous_base and 0 in frag_back_order and frag_back_order[0] != 0:
            frag_back_order = [0] + [idx for idx in frag_back_order if idx != 0]
        candidates.append((z_src, frag_back_order, False))

    best_score = base_acc + 0.08 * float(base_surv)
    best_pick: Optional[Tuple[float, int, List[int], np.ndarray, bool]] = None
    for z_src, order, is_lead_cand in candidates:
        if order == base_order and z_src is z_map:
            continue
        sc, acc, surv, z_ord = _eval_candidate(z_src, order)
        if sc > best_score:
            best_score = sc
            best_pick = (acc, surv, order, z_ord, is_lead_cand)

    if best_pick is None:
        return z_map, z_planes, colors, pal_lab, False

    win_acc, win_surv, win_order, win_z, win_is_lead = best_pick
    if not (win_acc >= base_acc + 0.08 or (win_surv > base_surv and win_acc >= base_acc + 0.03)):
        return z_map, z_planes, colors, pal_lab, False

    # Gently thicken sub-cuttable (< 1.25 mm) curved leadwork ribs on L_top when stained-glass leading is promoted to top
    # so peel hardening keeps all intermediate color swatches intact without rectangular bounding-box bloat.
    if win_is_lead:
        top_idx = n_planes - 1
        lead_m = (win_z == top_idx) & fg_mask
        min_r_px = 0.62 * max(float(ppm), 1.0)
        k3_el = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        for _ in range(2):
            dt_l = cv2.distanceTransform(
                np.pad(lead_m.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            thick_core = dt_l >= min_r_px
            if thick_core.any():
                d_core = cv2.distanceTransform((~thick_core).astype(np.uint8), cv2.DIST_L2, 5)
                thin_ribs = lead_m & (d_core > min_r_px)
            else:
                thin_ribs = lead_m
            if float(thin_ribs.sum()) < 0.04 * float(max(1, int(lead_m.sum()))):
                break
            lead_m = (lead_m | (cv2.dilate(thin_ribs.astype(np.uint8), k3_el) > 0)) & fg_mask
            lead_m = _close_micro_pinholes(lead_m, ppm, max_pinhole_mm2=1.5)
        win_z = np.where(lead_m, top_idx, win_z)

    new_planes = [dict(z_planes[old_i]) for old_i in win_order]
    new_colors = [colors[old_i] for old_i in win_order]
    new_pal = pal_lab[win_order].copy()
    return win_z, new_planes, new_colors, new_pal, True


def _restore_bezel_anchored_foreground_masses(
    z_map: np.ndarray,
    dists_in: np.ndarray,
    is_applique: Sequence[bool],
    is_centered_hero: Sequence[bool],
    ppm: float,
) -> np.ndarray:
    """Restore substantial outer-bezel-anchored foreground framing masses stripped off framed structural layers z>=2."""
    h, w = z_map.shape[:2]
    n_planes = int(dists_in.shape[2])
    if n_planes < 3:
        return z_map
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    eb = max(2, int(round(1.5 * ppm_f)))
    edge_band = np.zeros((h, w), dtype=bool)
    edge_band[:eb, :] = edge_band[-eb:, :] = True
    edge_band[:, :eb] = edge_band[:, -eb:] = True
    min_edge_contact_px = max(8, int(round(8.0 * ppm_f)))

    raw_z = np.argmin(dists_in, axis=2).astype(np.int32)
    out = z_map.copy()
    yy = np.arange(h)[:, None]
    xx = np.arange(w)[None, :]

    for k in range(2, n_planes):
        if is_applique[k] or is_centered_hero[k]:
            continue
        cur_area_mm2 = float((out == k).sum()) / p2
        assigned_d = dists_in[yy, xx, out]
        stripped = (raw_z == k) & (dists_in[:, :, k] <= 12.0) & (out != k) & ((assigned_d - dists_in[:, :, k]) >= 12.0)
        if not stripped.any():
            continue
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(stripped.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            a_mm2 = float(stats[cid, cv2.CC_STAT_AREA]) / p2
            if a_mm2 < _BEZEL_FRAMING_MIN_AREA_MM2:
                continue
            comp = lbls == cid
            if int((comp & edge_band).sum()) < min_edge_contact_px:
                continue
            share = a_mm2 / max(cur_area_mm2 + a_mm2, 1.0)
            if share >= _BEZEL_FRAMING_MIN_SHARE:
                out[comp] = k
                cur_area_mm2 += a_mm2
    return out


def _weld_near_bezel_framing_seams(interior_mask: np.ndarray, ppm: float) -> np.ndarray:
    """Extend substantial foreground framing masses within <=4.2 mm of outer edges to touch the border_ring with sturdy >=2.2 mm tabs."""
    if not interior_mask.any():
        return interior_mask
    h, w = interior_mask.shape[:2]
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    seam_px = max(3, int(round(4.2 * ppm_f)))
    tab_r = max(1, int(round(1.1 * ppm_f)))
    total_mm2 = float(interior_mask.sum()) / p2
    n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(interior_mask.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return interior_mask
    out = interior_mask.copy()
    for cid in range(1, n_cc):
        a_mm2 = float(stats[cid, cv2.CC_STAT_AREA]) / p2
        if a_mm2 < _BEZEL_FRAMING_MIN_AREA_MM2 or (a_mm2 / max(total_mm2, 1.0)) < min(_BEZEL_FRAMING_MIN_SHARE, 0.08):
            continue
        x0 = int(stats[cid, cv2.CC_STAT_LEFT])
        y0 = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        x1, y1 = x0 + bw - 1, y0 + bh - 1
        comp = lbls == cid
        if y0 <= seam_px:
            ys_hit, xs_hit = np.where(comp[:min(h, seam_px + 1), :])
            for yh, xh in zip(ys_hit.tolist(), xs_hit.tolist()):
                out[:yh + 1, max(0, xh - tab_r):min(w, xh + tab_r + 1)] = True
        if (h - 1 - y1) <= seam_px:
            y_start = max(0, h - 1 - seam_px)
            ys_hit, xs_hit = np.where(comp[y_start:, :])
            for yh, xh in zip(ys_hit.tolist(), xs_hit.tolist()):
                out[y_start + yh:, max(0, xh - tab_r):min(w, xh + tab_r + 1)] = True
        if x0 <= seam_px:
            ys_hit, xs_hit = np.where(comp[:, :min(w, seam_px + 1)])
            for yh, xh in zip(ys_hit.tolist(), xs_hit.tolist()):
                out[max(0, yh - tab_r):min(h, yh + tab_r + 1), :xh + 1] = True
        if (w - 1 - x1) <= seam_px:
            x_start = max(0, w - 1 - seam_px)
            ys_hit, xs_hit = np.where(comp[:, x_start:])
            for yh, xh in zip(ys_hit.tolist(), xs_hit.tolist()):
                out[max(0, yh - tab_r):min(h, yh + tab_r + 1), x_start + xh:] = True
    return out


def _trace_skeleton_polylines(skel: np.ndarray) -> List[List[Tuple[float, float]]]:
    """Trace a 1-pixel binary skeleton into clean single-pass open polylines split at branch junctions."""
    pts = np.argwhere(skel)
    if len(pts) < 2:
        return []
    active = {(int(y), int(x)) for y, x in pts}
    nbrs: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for y, x in active:
        ns = []
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if (dy or dx) and (y + dy, x + dx) in active:
                    ns.append((y + dy, x + dx))
        nbrs[(y, x)] = ns

    visited_edges: set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()
    chains: List[List[Tuple[float, float]]] = []

    def _edge_key(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (a, b) if a <= b else (b, a)

    def _walk(start: Tuple[int, int], nxt: Tuple[int, int]) -> List[Tuple[float, float]]:
        visited_edges.add(_edge_key(start, nxt))
        chain = [(float(start[1]), float(start[0])), (float(nxt[1]), float(nxt[0]))]
        prev, cur = start, nxt
        while len(nbrs[cur]) == 2:
            cands = [n for n in nbrs[cur] if n != prev]
            if not cands:
                break
            nn = cands[0]
            ek = _edge_key(cur, nn)
            if ek in visited_edges:
                break
            visited_edges.add(ek)
            chain.append((float(nn[1]), float(nn[0])))
            prev, cur = cur, nn
            if cur == start:
                break
        return chain

    for u in sorted(p for p, ns in nbrs.items() if len(ns) != 2):
        for v in sorted(nbrs[u]):
            if _edge_key(u, v) not in visited_edges:
                chains.append(_walk(u, v))
    for u in sorted(nbrs):
        for v in sorted(nbrs[u]):
            if _edge_key(u, v) not in visited_edges:
                chains.append(_walk(u, v))
    return chains


def _extract_safe_pen_layers(
    thin_strokes_in: np.ndarray,
    masks: List[np.ndarray],
    colors: List[str],
    plan_pen_accents: Sequence[Dict[str, Any]],
    pad_px: int,
    ppm: float,
) -> Tuple[List[Dict[str, Any]], int]:
    """Extract single-pass dark interior pen strokes strictly inside solid visible host sheets (pen_oob_vertices == 0)."""
    if not masks or not thin_strokes_in.any():
        return [], 0
    h, w = masks[0].shape
    ih, iw = thin_strokes_in.shape[:2]
    dark_full = np.zeros((h, w), dtype=bool)
    dark_full[pad_px:pad_px + ih, pad_px:pad_px + iw] = thin_strokes_in

    n = len(masks)
    occ = np.zeros((h, w), dtype=bool)
    vis: List[np.ndarray] = [np.zeros((h, w), dtype=bool)] * n
    for k in range(n - 1, -1, -1):
        vis[k] = masks[k] & (~occ)
        occ |= masks[k]

    r_safe = max(2, int(round(1.4 * ppm)))
    k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_safe + 1, 2 * r_safe + 1))
    planned_by_host: Dict[int, Dict[str, Any]] = {}
    for a in (plan_pen_accents or []):
        if isinstance(a, dict) and a.get("plane_z_idx") is not None:
            try:
                planned_by_host[int(a["plane_z_idx"])] = a
            except (TypeError, ValueError):
                continue
    pen_groups: List[Dict[str, Any]] = []
    min_len_px = max(12.0, 4.0 * ppm)
    eps = max(0.75, 0.22 * ppm)
    oob_vertices = 0

    for k in range(n):
        if k not in planned_by_host:
            continue
        safe_host = (cv2.erode(masks[k].astype(np.uint8), k_safe) > 0) & vis[k]
        cand = dark_full & safe_host
        if int(cand.sum()) < max(6, int(round(1.5 * ppm))):
            continue
        skel = _zhang_suen_thinning(cand, max_iters=60) & safe_host
        clean_polys: List[List[Tuple[float, float]]] = []
        for chain in _trace_skeleton_polylines(skel):
            length = sum(math.hypot(chain[i][0] - chain[i - 1][0], chain[i][1] - chain[i - 1][1]) for i in range(1, len(chain)))
            if length < min_len_px:
                continue
            arr = np.array(chain, dtype=np.float32).reshape(-1, 1, 2)
            simp = cv2.approxPolyDP(arr, eps, False).reshape(-1, 2)
            poly = [(float(pt[0]), float(pt[1])) for pt in simp]
            if len(poly) < 2:
                continue
            chk = np.zeros((h, w), dtype=np.uint8)
            cv2.polylines(chk, [np.round(simp).astype(np.int32)], False, 1, 1, cv2.LINE_8)
            if not ((chk > 0) & (~masks[k])).any():
                clean_polys.append(poly)

        if clean_polys:
            for poly in clean_polys:
                for x, y in poly:
                    ix, iy = int(round(x)), int(round(y))
                    if not (0 <= ix < w and 0 <= iy < h and masks[k][iy, ix]):
                        oob_vertices += 1
            spec_acc = planned_by_host.get(k, {})
            pen_groups.append({
                "host_layer_idx": int(k),
                "color": _normalize_hex(spec_acc.get("color_hex") or "#17191C"),
                "width_mm": float(spec_acc.get("stroke_mm") or 0.4),
                "polylines_px": clean_polys,
                "optional_accent": True,
                "label": str(spec_acc.get("target") or f"plane_{k}_line_accents"),
            })
    return pen_groups, oob_vertices


def _assign_bondings(
    masks: List[np.ndarray],
    is_applique: Sequence[bool],
    ppm: float,
    is_framed: bool,
    is_centered_hero: Optional[Sequence[bool]] = None,
) -> List[str]:
    """Assign physically honest BASE_SHEET / FOAM_TAPE / FLAT_GLUE bondings."""
    bondings: List[str] = []
    p2 = max(float(ppm) * float(ppm), 1e-6)
    for k, mk in enumerate(masks):
        if k == 0:
            bondings.append("BASE_SHEET")
        elif is_applique[k] or not mk.any():
            bondings.append("FLAT_GLUE")
        elif is_centered_hero is not None and k < len(is_centered_hero) and is_centered_hero[k]:
            area_mm2 = float(mk.sum()) / p2
            min_w = 7.0 if (area_mm2 >= 200.0 and not _touches_any_edge(mk)) else 9.5
            bondings.append("FOAM_TAPE" if _max_inscribed_width_mm(mk, ppm) >= min_w else "FLAT_GLUE")
        elif is_framed and (int(mk[0, :].any()) + int(mk[-1, :].any()) + int(mk[:, 0].any()) + int(mk[:, -1].any())) >= 3:
            bondings.append("FOAM_TAPE")
        else:
            bondings.append("FOAM_TAPE" if _max_inscribed_width_mm(mk, ppm) >= 11.5 else "FLAT_GLUE")
    return bondings


def realize_semantic_layers(
    adapted_rgb: np.ndarray,
    plan: Dict[str, Any],
    *,
    w_mm: float,
    h_mm: float,
    ppm: Optional[float] = None,
    mode: str = "shadowbox_framed",
    allow_multipiece_applique: bool = False,
    enable_pen_accents: bool = False,
    peeler_result: Optional[Dict[str, Any]] = None,
    style_profile: str = "classic",
) -> Dict[str, Any]:
    """Realize a flat adapted RGB artwork and AdaptationPlan into cuttable physical cardstock layers."""
    rgb_u8 = _to_uint8_rgb(adapted_rgb)
    z_planes = plan.get("z_planes") or []
    if not z_planes:
        raise ValueError("plan['z_planes'] must contain at least one plane.")
    wf, hf = float(w_mm), float(h_mm)
    if not (math.isfinite(wf) and math.isfinite(hf) and wf > 0.0 and hf > 0.0):
        raise ValueError(f"Invalid physical dimensions: {w_mm!r}x{h_mm!r} mm.")

    ppm_eff = float(ppm) if (ppm is not None and float(ppm) > 0.0) else 5.0
    is_framed = mode in _FRAMED_MODES
    pad_mm = min(5.0, 0.15 * min(wf, hf)) if is_framed else 0.0
    pad_px = max(4, int(round(pad_mm * ppm_eff))) if is_framed else 0
    in_w_px = max(16, int(round(max(10.0, wf - 2.0 * pad_mm) * ppm_eff)))
    in_h_px = max(16, int(round(max(10.0, hf - 2.0 * pad_mm) * ppm_eff)))
    full_w, full_h = in_w_px + 2 * pad_px, in_h_px + 2 * pad_px

    src_ar_in = float(rgb_u8.shape[1]) / max(1.0, float(rgb_u8.shape[0]))
    dst_ar_in = float(in_w_px) / max(1.0, float(in_h_px))
    if is_framed and max(src_ar_in / max(dst_ar_in, 1e-6), dst_ar_in / max(src_ar_in, 1e-6)) <= 1.15:
        interp_rgb = cv2.INTER_AREA if (rgb_u8.shape[1] >= in_w_px and rgb_u8.shape[0] >= in_h_px) else cv2.INTER_LINEAR
        interior_rgb = cv2.resize(rgb_u8, (in_w_px, in_h_px), interpolation=interp_rgb)
    else:
        interior_rgb = _fit_cover_rgb(rgb_u8, in_w_px, in_h_px)
    colors = [_normalize_hex(p.get("swatch_hex")) for p in z_planes]
    pal_lab = np.stack([_hex_to_lab(hx) for hx in colors], axis=0)
    n_planes = len(z_planes)

    fg_mask = np.ones((in_h_px, in_w_px), dtype=bool) if is_framed else _detect_diecut_subject_mask(interior_rgb, ppm=ppm_eff)
    thin_strokes_in = _detect_thin_dark_strokes(interior_rgb, ppm_eff) & fg_mask

    src_hw = (int(rgb_u8.shape[0]), int(rgb_u8.shape[1]))
    peeler_used = peeler_result
    if peeler_used is None or not isinstance(peeler_used, dict) or peeler_used.get("z_map") is None:
        peeler_used = peel_semantic_depth_map(
            interior_rgb,
            plan,
            api_key=None,
            is_framed=is_framed,
            fg_mask=fg_mask,
        )
    elif not isinstance(peeler_used.get("hero_backing_masks"), dict):
        peeler_used = sanitize_peeler_z_map_for_plan(
            peeler_used, plan, is_framed=is_framed, src_hw=src_hw
        )

    raw_peeled_z = np.asarray(peeler_used["z_map"], dtype=np.int32)
    if raw_peeled_z.shape != (in_h_px, in_w_px):
        raw_peeled_z = cv2.resize(
            raw_peeled_z.astype(np.uint8), (in_w_px, in_h_px), interpolation=cv2.INTER_NEAREST
        ).astype(np.int32)
    z_map = np.clip(raw_peeled_z, 0, max(0, n_planes - 1))
    mean_snap_de = float(peeler_used.get("mean_snap_de", 0.0))

    # Compute exact Lab distances to pal_lab so we can distinguish true z=0 luminous cutouts (windows/moon/sky)
    # from high-Delta-E drop-shadow / shading punch-throughs inside foreground silhouettes.
    lab_in = rgb_to_true_lab(interior_rgb).astype(np.float32)
    dists_in = np.linalg.norm(lab_in[:, :, None, :] - pal_lab[None, None, :, :], axis=3)
    z_map = _heal_spurious_z0_shadows(z_map, dists_in, ppm_eff)

    # Extract declared hero boxes early so thin dark hero rims/outlines (e.g. Espresso Bark balloon borders)
    # are protected from stroke erasure before z_map stabilization!
    hero_boxes_by_z = _extract_declared_hero_boxes_by_z(
        plan, peeler_used, full_h, full_w, pad_px, src_hw=src_hw
    )
    hero_boxes_in_by_z: Dict[int, List[Tuple[int, int, int, int]]] = {
        hz: [
            (max(0, y0 - pad_px), max(0, x0 - pad_px), max(1, min(in_h_px, y1 - pad_px)), max(1, min(in_w_px, x1 - pad_px)))
            for y0, x0, y1, x1 in boxes
        ]
        for hz, boxes in hero_boxes_by_z.items()
    }
    zidx_to_plane = {int(zp.get("z_idx", i)): i for i, zp in enumerate(z_planes)}
    hero_dark_zone_in = np.zeros((in_h_px, in_w_px), dtype=bool)
    hero_dark_planes: set[int] = set()
    for hz, h_bxs in hero_boxes_in_by_z.items():
        pi = zidx_to_plane.get(int(hz))
        if pi is not None and float(pal_lab[pi, 0]) < 65.0:
            hero_dark_planes.add(pi)
            for hy0, hx0, hy1, hx1 in h_bxs:
                hero_dark_zone_in[hy0:hy1, hx0:hx1] = True

    # Heal thin dark strokes onto surrounding host plane & absorb sub-cuttable specks while preserving peeled dark hero rims
    if thin_strokes_in.any():
        k_ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        n_cc, lbls, _, _ = cv2.connectedComponentsWithStats(thin_strokes_in.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            comp = lbls == cid
            # Never erase thin structural dark hero borders/ribs belonging to a dark planned cardstock plane!
            if hero_dark_planes:
                c_vals = z_map[comp]
                dark_hits = sum(int((c_vals == dp).sum()) for dp in hero_dark_planes)
                if dark_hits >= max(3, int(round(0.25 * float(c_vals.size)))) and (
                    not hero_dark_zone_in.any() or (comp & hero_dark_zone_in).any()
                ):
                    continue
            ring = (cv2.dilate(comp.astype(np.uint8), k_ring) > 0) & (~comp) & (~thin_strokes_in)
            if not ring.any():
                continue
            ring_vals, counts = np.unique(z_map[ring], return_counts=True)
            best_i = int(np.argmax(counts))
            dom_z = int(ring_vals[best_i])
            if float(counts[best_i]) / float(counts.sum()) >= 0.75 and float(pal_lab[dom_z, 0]) >= 32.0:
                z_map[comp] = dom_z

    _BANDED_RIM_HERO_RE = re.compile(
        r"(?:^|[_\W])(balloons?|lanterns?|lighthouses?|tents?|umbrellas?|kites?|striped|banded|chevron)(?:$|[_\W])",
        re.IGNORECASE,
    )
    _NO_BANDED_RIM_RE = re.compile(
        r"(?:^|[_\W])(pine|holly|boughs?|foliage|trees?|wreaths?|garlands?|leaves|cardinals?|birds?|baubles?|ornaments?|candles?|stockings?|poinsettias?|presents?|gifts?|bows?|nutcrackers?)(?:$|[_\W])",
        re.IGNORECASE,
    )
    banded_rim_planes: set[int] = set()
    for hz, h_bxs in hero_boxes_in_by_z.items():
        pi = zidx_to_plane.get(int(hz))
        if pi is not None and pi in hero_dark_planes:
            role_pi = str(z_planes[pi].get("role") or "")
            if _BANDED_RIM_HERO_RE.search(role_pi) and not _NO_BANDED_RIM_RE.search(role_pi):
                banded_rim_planes.add(pi)

    # Stabilize banded patterned heroes (e.g. banded hot-air balloons) when horizontal/wavy stripes split a hero
    # vertically along its outer edge: enforce a >= 2.45 mm solid outer lateral rim across <= 9.5 mm stripe gaps!
    if banded_rim_planes:
        p2_rim = max(ppm_eff * ppm_eff, 1e-6)
        rim_t_px = max(3, int(math.ceil(2.45 * ppm_eff)))
        close_v_px = max(7, int(math.ceil(9.5 * ppm_eff)))
        k_vclose = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, rim_t_px), close_v_px))
        k_rim_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim_t_px + 1, 2 * rim_t_px + 1))
        for hz, h_bxs in hero_boxes_in_by_z.items():
            tk = zidx_to_plane.get(int(hz))
            if tk is None or tk not in banded_rim_planes:
                continue
            full_tk = (z_map == tk) & fg_mask
            n_ftk, flbl, fst, _ = cv2.connectedComponentsWithStats(full_tk.astype(np.uint8), connectivity=8)
            sig_all = [c for c in range(1, n_ftk) if float(fst[c, cv2.CC_STAT_AREA]) / p2_rim >= 3.0]
            if len(sig_all) < 2:
                continue
            # Build seed component groups from declared hero boxes PLUS any unvisited vertically-aligned hero pairs
            cand_groups: List[set] = []
            visited_cids: set = set()
            for hy0, hx0, hy1, hx1 in h_bxs:
                if (hy1 - hy0) < 12 or (hx1 - hx0) < 12:
                    continue
                hit_cids = set(np.unique(flbl[hy0:hy1, hx0:hx1]).tolist()) & set(sig_all)
                if hit_cids:
                    cand_groups.append(hit_cids)
            is_balloon_role = "balloon" in str(z_planes[tk].get("role", "")).lower()
            if is_balloon_role:
                for sc in sig_all:
                    if int(fst[sc, cv2.CC_STAT_WIDTH]) <= int(round(0.60 * float(in_w_px))):
                        cand_groups.append({sc})
            for grp in cand_groups:
                if grp & visited_cids:
                    continue
                expanded = set(grp)
                changed_exp = True
                while changed_exp:
                    changed_exp = False
                    gx0 = min(int(fst[c, cv2.CC_STAT_LEFT]) for c in expanded)
                    gy0 = min(int(fst[c, cv2.CC_STAT_TOP]) for c in expanded)
                    gx1 = max(int(fst[c, cv2.CC_STAT_LEFT]) + int(fst[c, cv2.CC_STAT_WIDTH]) for c in expanded)
                    gy1 = max(int(fst[c, cv2.CC_STAT_TOP]) + int(fst[c, cv2.CC_STAT_HEIGHT]) for c in expanded)
                    gw = max(1, gx1 - gx0)
                    for c2 in sig_all:
                        if c2 in expanded:
                            continue
                        c2x0 = int(fst[c2, cv2.CC_STAT_LEFT])
                        c2y0 = int(fst[c2, cv2.CC_STAT_TOP])
                        c2w = int(fst[c2, cv2.CC_STAT_WIDTH])
                        c2h = int(fst[c2, cv2.CC_STAT_HEIGHT])
                        c2x1, c2y1 = c2x0 + c2w, c2y0 + c2h
                        if c2w > int(round(0.65 * float(in_w_px))) or c2h > int(round(0.65 * float(in_h_px))):
                            continue
                        v_gap = max(0, max(gy0, c2y0) - min(gy1, c2y1))
                        x_ov = min(gx1, c2x1) - max(gx0, c2x0)
                        if v_gap <= close_v_px and x_ov >= int(round(0.35 * float(max(1, min(gw, c2w))))):
                            expanded.add(c2)
                            changed_exp = True
                if len(expanded) < 2:
                    continue
                visited_cids |= expanded
                pad_b = max(2, int(round(2.0 * ppm_eff)))
                ry0 = max(0, min(int(fst[c, cv2.CC_STAT_TOP]) for c in expanded) - pad_b)
                rx0 = max(0, min(int(fst[c, cv2.CC_STAT_LEFT]) for c in expanded) - pad_b)
                ry1 = min(in_h_px, max(int(fst[c, cv2.CC_STAT_TOP]) + int(fst[c, cv2.CC_STAT_HEIGHT]) for c in expanded) + pad_b)
                rx1 = min(in_w_px, max(int(fst[c, cv2.CC_STAT_LEFT]) + int(fst[c, cv2.CC_STAT_WIDTH]) for c in expanded) + pad_b)
                sub_fg = fg_mask[ry0:ry1, rx0:rx1]
                sub_sig = np.isin(flbl[ry0:ry1, rx0:rx1], list(expanded)).astype(np.uint8)
                v_closed = cv2.morphologyEx(sub_sig, cv2.MORPH_CLOSE, k_vclose) > 0
                if int(cv2.connectedComponents(v_closed.astype(np.uint8), connectivity=8)[0] - 1) >= len(expanded):
                    continue
                er_core = cv2.erode(v_closed.astype(np.uint8), k_rim_in, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                # NEVER overwrite higher foreground layers above tk (e.g. black cardinal face mask or branch z > tk)!
                sub_zm = z_map[ry0:ry1, rx0:rx1]
                lat_rim = v_closed & (~er_core) & (~(sub_sig > 0)) & sub_fg & (sub_zm <= tk)
                if lat_rim.any():
                    z_map[ry0:ry1, rx0:rx1][lat_rim] = tk

                # Also reinforce sub-1.15 mm thin spokes inside patterned heroes (>= 2 interior cutouts) cleanly
                # so diamond/chevron ribs never fracture into disconnected islands during downstream peel checks!
                cur_sub_m = ((z_map[ry0:ry1, rx0:rx1] == tk) & sub_fg).astype(np.uint8)
                n_int_h = int(cv2.connectedComponents((binary_fill_holes(cur_sub_m > 0) & (cur_sub_m == 0)).astype(np.uint8), connectivity=8)[0] - 1)
                if n_int_h >= 2:
                    dt_sp = cv2.distanceTransform(np.pad(cur_sub_m, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    thin_sp = (cur_sub_m > 0) & (dt_sp < (0.58 * ppm_eff))
                    if thin_sp.any():
                        add_sp = (cv2.dilate(thin_sp.astype(np.uint8), _K3) > 0) & (cur_sub_m == 0) & sub_fg
                        if add_sp.any():
                            z_map[ry0:ry1, rx0:rx1][add_sp] = tk

    speck_px = max(3, int(round(0.35 * ppm_eff * ppm_eff)))
    speck_mask = np.zeros((in_h_px, in_w_px), dtype=bool)
    for k in range(n_planes):
        mk = (z_map == k).astype(np.uint8)
        if not mk.any():
            continue
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mk, connectivity=8)
        for cid in range(1, n_cc):
            if int(stats[cid, cv2.CC_STAT_AREA]) < speck_px:
                speck_mask |= (lbls == cid)
    if speck_mask.any() and (~speck_mask).any():
        _, nearest = distance_transform_edt(speck_mask, return_indices=True)
        z_map = np.where(speck_mask, z_map[nearest[0], nearest[1]], z_map)

    bridges_added = islands_promoted = islands_dropped = 0
    diecut_cumulative_mode = False
    if not is_framed:
        fg_tmp = [fg_mask.copy()]
        b, pr, dr, _det = _resolve_structural_sheet(
            0, fg_tmp, pal_lab[:1], [False], ppm_eff, False,
            allow_multipiece_applique=False, glow_protect_mask=None,
        )
        bridges_added += b
        islands_promoted += pr
        islands_dropped += dr
        fg_mask = fg_tmp[0]
        if not allow_multipiece_applique and n_planes >= 3:
            z_map, z_planes, colors, pal_lab, diecut_cumulative_mode = _maybe_reorder_diecut_cumulative_aperture(
                interior_rgb, z_map, dists_in, fg_mask, list(z_planes), colors, pal_lab, ppm_eff
            )
            if diecut_cumulative_mode:
                dists_in = np.linalg.norm(lab_in[:, :, None, :] - pal_lab[None, None, :, :], axis=3)

    z0_is_glow = bool(
        (not diecut_cumulative_mode)
        and (
            float(pal_lab[0, 0]) >= 62.0
            or str(z_planes[0].get("anchor_mode", "")).strip().lower() == "backed_window"
        )
    )
    luminous_win_in = (
        extract_luminous_z0_openings(lab_in, dists_in, z_map, pal_lab, z_planes, ppm_eff, fg_mask=fg_mask)
        if z0_is_glow
        else np.zeros((in_h_px, in_w_px), dtype=bool)
    )
    if luminous_win_in.any():
        z_map = np.where(luminous_win_in, 0, z_map)
    # Rescue isolated night-sky z=0 starlight cutouts (0.4-22 mm^2 in adapted_rgb) that fall below the 5.5 mm^2
    # architectural window floor so starry midnight skies retain crisp cuttable >=2.5 mm golden star apertures.
    if is_framed and z0_is_glow and n_planes >= 2:
        z0_role_s = str(z_planes[0].get("role") or "").lower()
        z1_role_s = str(z_planes[1].get("role") or "").lower()
        if (
            float(pal_lab[1, 0]) <= 40.0
            and (float(pal_lab[0, 0]) - float(pal_lab[1, 0])) >= 35.0
            and any(t in z1_role_s for t in ("sky", "night", "star", "twilight", "backdrop"))
        ):
            p2_st = max(ppm_eff * ppm_eff, 1e-6)
            # Sample un-averaged full-res rgb_u8 via INTER_NEAREST so crisp 3-6px golden stars in dark navy sky
            # are not dimmed below L* threshold by INTER_AREA downsampling!
            if max(src_ar_in / max(dst_ar_in, 1e-6), dst_ar_in / max(src_ar_in, 1e-6)) <= 1.15:
                nn_rgb_st = cv2.resize(rgb_u8, (in_w_px, in_h_px), interpolation=cv2.INTER_NEAREST)
            else:
                nn_rgb_st = interior_rgb
            nn_lab_st = rgb_to_true_lab(nn_rgb_st).astype(np.float32)
            nn_d0_st = np.linalg.norm(nn_lab_st - pal_lab[0][None, None, :], axis=2)
            nn_d1_st = np.linalg.norm(nn_lab_st - pal_lab[1][None, None, :], axis=2)
            star_cand = (
                fg_mask
                & (~luminous_win_in)
                & (
                    ((dists_in[:, :, 0] <= 26.0) & (lab_in[:, :, 0] >= max(56.0, float(pal_lab[0, 0]) - 20.0)) & ((dists_in[:, :, 0] + 3.0) < dists_in[:, :, 1]))
                    | ((nn_d0_st <= 26.0) & (nn_lab_st[:, :, 0] >= max(54.0, float(pal_lab[0, 0]) - 22.0)) & ((nn_d0_st + 3.0) < nn_d1_st))
                )
            )
            if star_cand.any():
                r_clr = max(2, int(round(1.5 * ppm_eff)))
                k_clr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clr + 1, 2 * r_clr + 1))
                fg_hi_dil = cv2.dilate(((z_map >= 2) & fg_mask).astype(np.uint8), k_clr) > 0
                r_stamp = max(3, int(math.ceil(1.20 * ppm_eff)))
                margin_st = max(7, int(round(7.5 * ppm_eff)))
                min_sep_px = 4.6 * ppm_eff
                n_sc, sc_lbl, sc_st, sc_cent = cv2.connectedComponentsWithStats(star_cand.astype(np.uint8), connectivity=8)
                star_hits: List[Tuple[float, float, float]] = []
                for sc_i in range(1, n_sc):
                    a_mm2 = float(sc_st[sc_i, cv2.CC_STAT_AREA]) / p2_st
                    if not (0.12 <= a_mm2 <= 22.0):
                        continue
                    cx_s, cy_s = float(sc_cent[sc_i][0]), float(sc_cent[sc_i][1])
                    if (
                        cx_s < margin_st
                        or cx_s > (in_w_px - margin_st)
                        or cy_s < margin_st
                        or cy_s > min(in_h_px - margin_st, int(0.68 * in_h_px))
                    ):
                        continue
                    bw_s = max(1, int(sc_st[sc_i, cv2.CC_STAT_WIDTH]))
                    bh_s = max(1, int(sc_st[sc_i, cv2.CC_STAT_HEIGHT]))
                    if max(bw_s, bh_s) / float(min(bw_s, bh_s)) > 2.8:
                        continue
                    comp_s = sc_lbl == sc_i
                    if (comp_s & fg_hi_dil).any():
                        continue
                    ring_s = (cv2.dilate(comp_s.astype(np.uint8), k_clr) > 0) & (~comp_s) & fg_mask
                    if not ring_s.any():
                        continue
                    if float((z_map[ring_s] == 1).sum()) / float(max(1, int(ring_s.sum()))) < 0.75:
                        continue
                    star_hits.append((a_mm2, cx_s, cy_s))
                star_hits.sort(key=lambda t: t[0], reverse=True)
                placed_xy: List[Tuple[float, float]] = []
                stamp_u8 = np.zeros((in_h_px, in_w_px), dtype=np.uint8)
                for _a_s, cx_s, cy_s in star_hits:
                    if len(placed_xy) >= 10:
                        break
                    if any(math.hypot(cx_s - px, cy_s - py) < min_sep_px for px, py in placed_xy):
                        continue
                    ix_s, iy_s = int(round(cx_s)), int(round(cy_s))
                    tmp_s = np.zeros((in_h_px, in_w_px), dtype=np.uint8)
                    cv2.circle(tmp_s, (ix_s, iy_s), r_stamp, 1, -1, lineType=cv2.LINE_8)
                    if ((tmp_s > 0) & fg_hi_dil).any():
                        continue
                    stamp_u8 |= tmp_s
                    placed_xy.append((cx_s, cy_s))
                if placed_xy:
                    star_open = (stamp_u8 > 0) & fg_mask
                    luminous_win_in |= star_open
                    z_map = np.where(star_open, 0, z_map)
    # Prevent giant lower-half L00 glow leaks behind foliage on dark night-sky shadowboxes (when z=0 is stars/moon glow)
    if is_framed and z0_is_glow and n_planes >= 3:
        z0_role_l = str(z_planes[0].get("role") or "").lower()
        z1_role_l = str(z_planes[1].get("role") or "").lower()
        is_night_sky_z1 = (
            float(pal_lab[1, 0]) <= 40.0
            and any(tok in z1_role_l for tok in ("night", "sky", "backdrop"))
            and not any(tok in z0_role_l for tok in ("fire", "hearth", "flame", "ground", "snow", "hill", "sand", "beach", "window", "lantern"))
            and any(tok in z0_role_l for tok in ("star", "moon", "glow", "highlight", "accent"))
        )
        if is_night_sky_z1:
            z0_in_chk = (z_map == 0) & fg_mask
            if z0_in_chk.any():
                min_leak_px = max(40, int(round(160.0 * max(ppm_eff * ppm_eff, 1e-6))))
                z0_hero_union = np.zeros((in_h_px, in_w_px), dtype=bool)
                for hy0, hx0, hy1, hx1 in (hero_boxes_in_by_z.get(0) or ()):
                    z0_hero_union[hy0:hy1, hx0:hx1] = True
                n_lz, lbl_lz, st_lz, cent_lz = cv2.connectedComponentsWithStats(z0_in_chk.astype(np.uint8), connectivity=8)
                for lcid in range(1, n_lz):
                    area_lc = int(st_lz[lcid, cv2.CC_STAT_AREA])
                    cy_lc = float(cent_lz[lcid][1])
                    if area_lc < min_leak_px or cy_lc < 0.42 * float(in_h_px):
                        continue
                    lc_m = lbl_lz == lcid
                    if z0_hero_union.any() and (lc_m & z0_hero_union).any():
                        continue
                    z_map[lc_m] = 1
                    if luminous_win_in.any():
                        luminous_win_in[lc_m] = False
    # On die-cuts with luminous z=0 backing, pale exterior highlights touching ~fg_mask along upper hero rooflines
    # (e.g. pale cream masonry battlements on a castle) belong to the adjacent hero plane, NOT z=0 sky stars!
    if (not is_framed) and z0_is_glow and n_planes >= 3:
        z0_fg = (z_map == 0) & fg_mask
        ext_touch = (cv2.dilate((~fg_mask).astype(np.uint8), _K3) > 0) & z0_fg
        if ext_touch.any():
            n_z0, lbl_z0, st_z0, _ = cv2.connectedComponentsWithStats(z0_fg.astype(np.uint8), connectivity=8)
            max_stray_px = int(round(160.0 * max(ppm_eff * ppm_eff, 1e-6)))
            for cid in range(1, n_z0):
                a_px = int(st_z0[cid, cv2.CC_STAT_AREA])
                if a_px < 4 or a_px > max_stray_px:
                    continue
                comp = lbl_z0 == cid
                if not (comp & ext_touch).any():
                    continue
                ring_fg = (cv2.dilate(comp.astype(np.uint8), _K3) > 0) & (~comp) & fg_mask & (z_map > 0)
                if not ring_fg.any():
                    continue
                rv, rc = np.unique(z_map[ring_fg], return_counts=True)
                hi_share = float(sum(int(c) for v, c in zip(rv.tolist(), rc.tolist()) if int(v) >= 2)) / float(max(int(rc.sum()), 1))
                if hi_share >= 0.45:
                    hi_cands = [int(v) for v in rv.tolist() if int(v) >= 2]
                    tgt_z = min(hi_cands, key=lambda kz: float(np.median(dists_in[:, :, kz][comp])))
                    z_map[comp] = tgt_z
    glow_z0_in = (
        ((z_map == 0) & (dists_in[:, :, 0] <= 18.0) & fg_mask) | luminous_win_in
        if z0_is_glow
        else np.zeros((in_h_px, in_w_px), dtype=bool)
    )
    glow_z0_full = np.zeros((full_h, full_w), dtype=bool)
    glow_z0_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = glow_z0_in
    luminous_open_in = glow_z0_in.copy()
    if n_planes > 1 and str(z_planes[1].get("anchor_mode", "")).strip().lower() == "backed_window":
        luminous_open_in |= (z_map == 1) & fg_mask

    # Reuse declared hero boxes extracted above so structural single-CC pruning never deletes a hero!
    all_hero_boxes_full: List[Tuple[int, int, int, int]] = []
    all_hero_boxes_in: List[Tuple[int, int, int, int]] = []
    _seen_hb_f: set[Tuple[int, int, int, int]] = set()
    _in_area_f = float(max(1, in_h_px * in_w_px))
    for _hz, _bxs in hero_boxes_by_z.items():
        for _y0, _x0, _y1, _x1 in _bxs:
            _key_f = (int(_y0), int(_x0), int(_y1), int(_x1))
            if _key_f in _seen_hb_f:
                continue
            if float((_y1 - _y0) * (_x1 - _x0)) / _in_area_f >= 0.60:
                continue
            _seen_hb_f.add(_key_f)
            all_hero_boxes_full.append(_key_f)
            all_hero_boxes_in.append((
                max(0, _y0 - pad_px),
                max(0, _x0 - pad_px),
                max(1, min(in_h_px, _y1 - pad_px)),
                max(1, min(in_w_px, _x1 - pad_px)),
            ))
    lab_full = np.zeros((full_h, full_w, 3), dtype=np.float32)
    lab_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = lab_in
    valid_in_full = np.zeros((full_h, full_w), dtype=bool)
    valid_in_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = fg_mask
    hero_labs_by_z: Dict[int, np.ndarray] = {
        int(zp.get("z_idx", i)): pal_lab[i] for i, zp in enumerate(z_planes)
    }
    raw_backing_by_z = peeler_used.get("hero_backing_masks") if isinstance(peeler_used.get("hero_backing_masks"), dict) else {}
    backing_in_by_z: Dict[int, np.ndarray] = {}
    if not diecut_cumulative_mode and raw_backing_by_z:
        for b_z, b_arr in raw_backing_by_z.items():
            if not isinstance(b_arr, np.ndarray) or b_arr.ndim != 2 or not np.any(b_arr):
                continue
            bu8 = (b_arr > 0).astype(np.uint8)
            if bu8.shape != (in_h_px, in_w_px):
                bu8 = cv2.resize(bu8, (in_w_px, in_h_px), interpolation=cv2.INTER_NEAREST)
            bm = (bu8 > 0) & fg_mask & (~luminous_open_in)
            if bm.any():
                backing_in_by_z[int(b_z)] = bm

    is_applique = [False] * n_planes
    is_centered_hero = [False] * n_planes
    is_explicit_centered_plane = [False] * n_planes
    if allow_multipiece_applique:
        for k in range(1, n_planes):
            plane_k = z_planes[k]
            anchor = str(plane_k.get("anchor_mode", "frame_anchored"))
            explicit_mp = plane_k.get("allow_multipiece", None)
            if bool(explicit_mp) or anchor == "multipiece_applique":
                is_applique[k] = True
            elif explicit_mp is None and _is_decorative_applique_candidate(z_map, k, anchor, ppm_eff):
                is_applique[k] = True
        # Promote foreground botanical foliage/bough/branch/face-mask overlays (k in 2..4) over a full-sheet L01
        # sky/backdrop to multipiece FLAT_GLUE so 1-CC framing doesn't flood lower sky into a giant mountain/bark
        # slab over hanging baubles, branches, or text plaques!
        if is_framed and n_planes >= 4:
            z1_cov = float(((z_map >= 1) & fg_mask).mean()) if fg_mask.any() else 0.0
            if z1_cov >= 0.88:
                for k_bot in range(2, min(n_planes, 5)):
                    if is_applique[k_bot] or is_centered_hero[k_bot]:
                        continue
                    role_bot = str(z_planes[k_bot].get("role") or "")
                    if _LANDFORM_OR_BG_ROLE_RE.search(role_bot):
                        continue
                    if not re.search(
                        r"(?:^|[_\W])(pine|holly|bough|boughs|foliage|leaf|leaves|garland|wreath|branch|branches|bark|twig|greenery|face_mask)(?:$|[_\W])",
                        role_bot,
                        re.IGNORECASE,
                    ):
                        continue
                    zk_m = (z_map == k_bot) & fg_mask
                    zk_cov = float(zk_m.sum()) / float(max(1, int(fg_mask.sum()))) if fg_mask.any() else 0.0
                    zk_cnt = int(zk_m.sum())
                    if zk_cnt >= 40 and zk_cov <= 0.35:
                        top_cnt = int(zk_m[:int(round(0.40 * in_h_px)), :].sum())
                        mid_cnt = int(zk_m[int(round(0.42 * in_h_px)):int(round(0.62 * in_h_px)), :].sum())
                        bot_cnt = int(zk_m[int(round(0.65 * in_h_px)):, :].sum())
                        if (top_cnt >= 0.15 * zk_cnt and bot_cnt >= 0.15 * zk_cnt and mid_cnt <= 0.10 * zk_cnt) or zk_cov <= (0.45 if k_bot == 2 else 0.28):
                            is_applique[k_bot] = True

    # Detect up to 2 sturdy centered foam/laminated heroes so they mount cleanly atop lower sheets
    # without growing awkward sky-crossing bridges! Prioritize explicit centered_foam_hero plans first.
    dual_centered_hero_in: Dict[int, Tuple[np.ndarray, List[Dict[str, Any]]]] = {}
    if is_framed:
        centered_cands: List[Tuple[int, int, int]] = []
        for k in range(1, n_planes):
            if is_applique[k]:
                continue
            raw_anchor = z_planes[k].get("anchor_mode")
            anchor = str(raw_anchor).strip().lower() if raw_anchor is not None else ""
            role_k = str(z_planes[k].get("role") or "")
            is_exp = anchor == "centered_foam_hero"
            if _is_centered_foam_hero_candidate(
                z_map, k, anchor, ppm_eff, glow_protect_mask=glow_z0_in, role=role_k
            ):
                centered_cands.append((1 if is_exp else 0, int((z_map == k).sum()), k))
        centered_cands.sort(reverse=True)
        for is_exp_flag, _, k_ch in centered_cands[:_MAX_CENTERED_HERO_SHEETS]:
            is_centered_hero[k_ch] = True
            is_explicit_centered_plane[k_ch] = bool(is_exp_flag)

        # When allow_multipiece_applique=True and a centered_foam_hero plane has >=2 distinct declared focal
        # hero components (e.g. 2 hot-air balloons, 3 baubles, 4 snowflakes), retain ALL matching heroes
        # as a clean multi-piece FLAT_GLUE hero applique backed on solid lower layers instead of deleting Hero #2/#3/#4!
        if allow_multipiece_applique:
            for k_ch in range(1, n_planes):
                if not is_centered_hero[k_ch]:
                    continue
                plane_zi_ch = int(z_planes[k_ch].get("z_idx", k_ch))
                mk_ch = (z_map == k_ch) & fg_mask
                back_ch = backing_in_by_z.get(plane_zi_ch)
                if back_ch is not None:
                    mk_ch = (mk_ch | back_ch) & fg_mask
                ch_boxes_for_k = list(hero_boxes_in_by_z.get(plane_zi_ch) or ())
                if len(ch_boxes_for_k) < 2 and len(all_hero_boxes_in) >= 2:
                    p2_ch = max(ppm_eff * ppm_eff, 1e-6)
                    for hb in all_hero_boxes_in:
                        if hb in ch_boxes_for_k:
                            continue
                        hy0, hx0, hy1, hx1 = hb
                        ov_px = int(mk_ch[hy0:hy1, hx0:hx1].sum())
                        b_area = max(1, (hy1 - hy0) * (hx1 - hx0))
                        if ov_px >= max(25, int(round(0.15 * float(b_area)))) or (float(ov_px) / p2_ch) >= 100.0:
                            ch_boxes_for_k.append(hb)
                dual_res = _detect_dual_centered_hero_mask(
                    mk_ch,
                    (z_map > k_ch) & fg_mask,
                    ch_boxes_for_k,
                    ppm_eff,
                    glow_protect_mask=glow_z0_in,
                )
                if dual_res is not None:
                    dual_centered_hero_in[k_ch] = dual_res
                    is_applique[k_ch] = True
                    is_centered_hero[k_ch] = False
                else:
                    # Also promote when one hero silhouette's swatch splits across >=2 major disconnected parts
                    # INSIDE its declared hero bbox(es) (e.g. Nutcracker dark hat + belt + boots), never for a
                    # stray background boulder/rock blob outside the hero's bbox!
                    p2_ch_sp = max(ppm_eff * ppm_eff, 1e-6)
                    k_sp_gap = max(3, int(round(4.0 * ppm_eff)) | 1)
                    closed_sp = cv2.morphologyEx(mk_ch.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sp_gap, k_sp_gap)))
                    n_sp, sp_lbl, st_sp, _ = cv2.connectedComponentsWithStats(closed_sp, connectivity=8)
                    ch_box_mask_sp: Optional[np.ndarray] = None
                    if ch_boxes_for_k:
                        ch_box_mask_sp = np.zeros_like(mk_ch, dtype=bool)
                        for hy0_s, hx0_s, hy1_s, hx1_s in ch_boxes_for_k:
                            ch_box_mask_sp[max(0, hy0_s):min(in_h_px, hy1_s), max(0, hx0_s):min(in_w_px, hx1_s)] = True
                    major_sp = 0
                    for sc_i in range(1, n_sp):
                        sc_px = int(st_sp[sc_i, cv2.CC_STAT_AREA])
                        if (float(sc_px) / p2_ch_sp) < 45.0:
                            continue
                        if ch_box_mask_sp is not None:
                            if float(((sp_lbl == sc_i) & ch_box_mask_sp).sum()) < 0.25 * float(max(sc_px, 1)):
                                continue
                        major_sp += 1
                    if major_sp >= 2:
                        is_applique[k_ch] = True
                        is_centered_hero[k_ch] = False

        # Reassign high-Delta-E chromatic shadow leaks (e.g. dark blue wet street shadows) off achromatic near-black
        # foreground sheets onto their hue-matched lower structural plane before bezel restoration!
        if not diecut_cumulative_mode:
            z_before_chrom = z_map
            z_map = _heal_chromatic_shadows_on_dark_foreground(
                z_map, lab_in, dists_in, pal_lab, is_applique, is_centered_hero, fg_mask, ppm_eff
            )
            # Keep offline-synthesized reference_depth_map consistent with healed chromatic shadows (never altering online Gemini depth!)
            if (
                isinstance(peeler_used, dict)
                and not bool((peeler_used.get("peeler_meta") or {}).get("used_llm", False))
                and isinstance(peeler_used.get("reference_depth_map"), np.ndarray)
            ):
                healed_chrom = z_map != z_before_chrom
                if healed_chrom.any():
                    ref_d_orig = peeler_used["reference_depth_map"]
                    hm_rs = (
                        cv2.resize(healed_chrom.astype(np.uint8), (ref_d_orig.shape[1], ref_d_orig.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                        if ref_d_orig.shape[:2] != healed_chrom.shape[:2]
                        else healed_chrom
                    )
                    zm_rs = (
                        cv2.resize(z_map.astype(np.uint8), (ref_d_orig.shape[1], ref_d_orig.shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.float32)
                        if ref_d_orig.shape[:2] != z_map.shape[:2]
                        else z_map.astype(np.float32)
                    )
                    ref_d_upd = np.where(hm_rs, zm_rs / max(float(n_planes - 1), 1.0), ref_d_orig).astype(np.float32)
                    peeler_used = {**peeler_used, "reference_depth_map": ref_d_upd}

        # Preserve dual-corner outer-bezel-anchored framing masses (e.g. right foreground pines on viaduct)
        # stripped by peeler hero-pruning off framed structural foreground sheets z >= 2!
        z_map = _restore_bezel_anchored_foreground_masses(
            z_map, dists_in, is_applique, is_centered_hero, ppm_eff
        )

    # Fill z_struct behind each applique AND centered_foam_hero plane k strictly from structural planes < k so
    # continuous sky/ocean backing layers run cleanly beneath raised center heroes for solid foam-pad mounting!
    # Inside declared focal hero bboxes, prefer nearest NON-BACKGROUND structural backing (z >= 2 or the hero's
    # own dominant backing plane) so z=1 dark night sky NEVER slices across a hanging bauble or hijacks it!
    bg_struct_ids: set[int] = {0}
    if is_framed and n_planes >= 2:
        z1_role_l = str(z_planes[1].get("role") or "").lower()
        if z0_is_glow or any(tok in z1_role_l for tok in ("sky", "night", "backdrop", "background", "water", "ocean", "pond", "horizon")):
            bg_struct_ids.add(1)
    eff_style_profile = str(plan.get("style_profile") or style_profile or "classic").strip().lower()
    object_native_enabled = is_object_native_mode_enabled(
        style_profile=eff_style_profile,
        diecut_cumulative_aperture_stack=diecut_cumulative_mode,
        mode=mode,
    )
    amodal_res: Dict[str, Any] = {
        "enabled": False,
        "object_assemblies": [],
        "true_aperture_mask": np.zeros((in_h_px, in_w_px), dtype=bool),
        "reveals_z_map": np.full((in_h_px, in_w_px), -1, dtype=np.int32),
        "true_aperture_bboxes_px": [],
        "completed_masks": {},
        "layer_metadata": [{"z_idx": int(zp.get("z_idx", i))} for i, zp in enumerate(z_planes)],
        "support_layer_indices": {},
    }
    if object_native_enabled:
        focal_heroes_plan = (
            plan.get("focal_heroes")
            or (peeler_used.get("peeler_meta") or {}).get("hero_summaries")
        )
        amodal_res = apply_object_native_amodal(
            z_map,
            z_planes,
            object_assemblies=plan.get("object_assemblies"),
            focal_heroes=focal_heroes_plan,
            adapted_rgb=interior_rgb,
            glow_z0_in=glow_z0_in,
            luminous_win_open=luminous_win_in,
            bg_set=bg_struct_ids,
            fg_mask=fg_mask,
            is_framed=is_framed,
            ppm=ppm_eff,
            style_profile=eff_style_profile,
            diecut_cumulative_aperture_stack=diecut_cumulative_mode,
            mode=mode,
        )
    amodal_completed_masks: Dict[int, np.ndarray] = amodal_res.get("completed_masks") or {}
    amodal_meta_by_plane: List[Dict[str, Any]] = list(
        amodal_res.get("layer_metadata")
        or [{"z_idx": int(zp.get("z_idx", i))} for i, zp in enumerate(z_planes)]
    )
    while len(amodal_meta_by_plane) < n_planes:
        idx_pad = len(amodal_meta_by_plane)
        amodal_meta_by_plane.append({"z_idx": int(z_planes[idx_pad].get("z_idx", idx_pad))})
    t_ap_in = (
        amodal_res["true_aperture_mask"]
        if (isinstance(amodal_res.get("true_aperture_mask"), np.ndarray) and amodal_res["true_aperture_mask"].shape == (in_h_px, in_w_px))
        else np.zeros((in_h_px, in_w_px), dtype=bool)
    )
    reveals_z_map_in = (
        amodal_res["reveals_z_map"]
        if (isinstance(amodal_res.get("reveals_z_map"), np.ndarray) and amodal_res["reveals_z_map"].shape == (in_h_px, in_w_px))
        else np.full((in_h_px, in_w_px), -1, dtype=np.int32)
    )
    t_ap_full = np.zeros((full_h, full_w), dtype=bool)
    t_ap_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = t_ap_in
    reveals_z_map_full = np.full((full_h, full_w), -1, dtype=np.int32)
    reveals_z_map_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = reveals_z_map_in

    def _ap_mask_for_k_in(k_val: int) -> np.ndarray:
        if not t_ap_in.any():
            return t_ap_in
        return t_ap_in & (reveals_z_map_in >= 0) & (reveals_z_map_in < int(k_val))

    def _ap_mask_for_k_full(k_val: int) -> np.ndarray:
        if not t_ap_full.any():
            return t_ap_full
        return t_ap_full & (reveals_z_map_full >= 0) & (reveals_z_map_full < int(k_val))

    def _is_amodal_protected_k(k_val: int) -> bool:
        if not amodal_res.get("enabled") or not (0 <= k_val < len(amodal_meta_by_plane)):
            return False
        mk_meta = amodal_meta_by_plane[k_val]
        return bool(mk_meta.get("amodal_completed")) or str(mk_meta.get("support_mode") or "") in ("amodal_base", "occluded_subpart")

    def _is_any_assembly_part_k(k_val: int) -> bool:
        if not amodal_res.get("enabled") or not (0 <= k_val < len(amodal_meta_by_plane)):
            return False
        return bool(amodal_meta_by_plane[k_val].get("assembly_ids"))

    floating_ids = [k for k in range(1, n_planes) if is_applique[k] or is_centered_hero[k]]
    # Prevent hero-wormhole floating wings on framed structural landform/terrace layers: when a frame-anchored
    # structural plane k_s >= 5 already has >= 60% of its pixels anchored to the frame border (outside floating_ids),
    # reassign ONLY minor (<= 18%) un-anchored distant color-alias islands that WOULD tunnel through an overlapping
    # floating hero silhouette (connected with flt_all_in, disconnected without flt_all_in) and are >= 60% enclosed
    # along their non-hero perimeter by a single lower structural non-glow/non-aurora landform plane!
    if is_framed and (not diecut_cumulative_mode) and floating_ids:
        flt_all_in = np.isin(z_map, floating_ids) & fg_mask
        seam_r_px = max(2, int(round(2.0 * ppm_eff)))
        edge_band_in = np.zeros((in_h_px, in_w_px), dtype=bool)
        edge_band_in[:seam_r_px, :] = edge_band_in[-seam_r_px:, :] = True
        edge_band_in[:, :seam_r_px] = edge_band_in[:, -seam_r_px:] = True
        _glow_role_re = re.compile(r"(?:^|[_\W])(aurora|glow|beam|curtain|star|stars|reflection)(?:$|[_\W])", re.IGNORECASE)
        for k_s in range(n_planes - 1, 4, -1):
            if is_applique[k_s] or is_centered_hero[k_s]:
                continue
            pzi_s = int(z_planes[k_s].get("z_idx", k_s))
            if hero_boxes_in_by_z.get(pzi_s):
                continue
            role_ks = str(z_planes[k_s].get("role") or "")
            if not _LANDFORM_OR_BG_ROLE_RE.search(role_ks):
                continue
            own_ks = (z_map == k_s) & fg_mask
            tot_own_ks = int(own_ks.sum())
            if tot_own_ks < 64:
                continue
            supp_no_flt = (z_map >= k_s) & (~flt_all_in) & fg_mask
            n_sk, lbl_sk = cv2.connectedComponents(supp_no_flt.astype(np.uint8), connectivity=8)
            if n_sk <= 2:
                continue
            anch_lbls = np.unique(lbl_sk[supp_no_flt & edge_band_in])
            anch_lbls = anch_lbls[anch_lbls > 0]
            if anch_lbls.size == 0:
                continue
            anch_mask = np.isin(lbl_sk, anch_lbls)
            if float((own_ks & anch_mask).sum()) < 0.60 * float(tot_own_ks):
                continue
            supp_with_flt = ((z_map >= k_s) | flt_all_in) & fg_mask
            _, lbl_wf = cv2.connectedComponents(supp_with_flt.astype(np.uint8), connectivity=8)
            wf_anch_lbls = np.unique(lbl_wf[anch_mask])
            wf_anch_lbls = wf_anch_lbls[wf_anch_lbls > 0]
            wf_anch_mask = np.isin(lbl_wf, wf_anch_lbls)
            orph_ks = own_ks & (~anch_mask) & wf_anch_mask
            if not orph_ks.any():
                continue
            n_ok, lbl_ok, st_ok, _ = cv2.connectedComponentsWithStats(orph_ks.astype(np.uint8), connectivity=8)
            for ocid in range(1, n_ok):
                area_ok = int(st_ok[ocid, cv2.CC_STAT_AREA])
                if area_ok < 4 or float(area_ok) > 0.18 * float(tot_own_ks):
                    continue
                ocomp = lbl_ok == ocid
                if not bool(((cv2.dilate(ocomp.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0) & flt_all_in).any()):
                    continue
                oring = (cv2.dilate(ocomp.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0) & (~ocomp) & fg_mask & (~flt_all_in) & (z_map < k_s)
                if not oring.any():
                    continue
                ovals, ocnts = np.unique(z_map[oring], return_counts=True)
                non_z0 = [
                    (int(v), int(c))
                    for v, c in zip(ovals.tolist(), ocnts.tolist())
                    if int(v) > 0
                    and not is_applique[int(v)]
                    and not is_centered_hero[int(v)]
                    and not _glow_role_re.search(str(z_planes[int(v)].get("role") or ""))
                ]
                if non_z0:
                    tot_or = float(ocnts.sum())
                    dom_v, dom_c = max(non_z0, key=lambda t: t[1])
                    if float(dom_c) / max(tot_or, 1.0) >= 0.60:
                        z_map[ocomp] = dom_v

    z_struct = z_map.copy()
    sky_fill_all = np.zeros((in_h_px, in_w_px), dtype=bool)
    if floating_ids:
        non_flt = (~np.isin(z_map, floating_ids)) & fg_mask
        is_bg_struct_px = np.isin(z_map, list(bg_struct_ids))
        non_bg_fg_in = (~is_bg_struct_px) & fg_mask
        for k in floating_ids:
            flt_k = (z_map == k) & fg_mask
            if not flt_k.any():
                continue
            struct_below = non_flt & (z_map < k)
            # When filling structural backing behind a centered_foam_hero or applique (e.g. solid cabin walls around
            # glowing z=0 windows), propagate ONLY non-glow solid structural planes (z > 0) when available so interior
            # z=0 glowing windows stay crisp open holes WITHOUT punching a giant hero-sized void through L01..L_{k-1}!
            struct_below_solid = struct_below & (z_map > 0) if (k > 1 and z0_is_glow) else struct_below
            fill_src = struct_below_solid if struct_below_solid.any() else struct_below
            # For floating sky hero appliques (e.g. hot-air balloons surrounded >= 55% by sky z=0/z=1),
            # back them strictly with sky (preferring z=1 sky over z=2 river/canyon ground!) so lower terrain
            # sheets never grow floating sky blobs and bridge across the sky between two balloons!
            sky_fill_mask_k = np.zeros_like(flt_k, dtype=bool)
            if is_applique[k] and len(bg_struct_ids) >= 2:
                sky_only = fill_src & is_bg_struct_px
                if sky_only.any():
                    n_fc, fc_lbl = cv2.connectedComponents(flt_k.astype(np.uint8), connectivity=8)
                    sky_fill_mask = np.zeros_like(flt_k, dtype=bool)
                    for fc_i in range(1, n_fc):
                        fc_m = fc_lbl == fc_i
                        ring_fc = (cv2.dilate(fc_m.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0) & (~fc_m) & fg_mask
                        if ring_fc.any():
                            sky_share = float((ring_fc & is_bg_struct_px).sum()) / float(max(int(ring_fc.sum()), 1))
                            if sky_share >= 0.55:
                                sky_fill_mask |= fc_m
                    sky_fill_mask_k = sky_fill_mask
                    sky_fill_all |= sky_fill_mask
                    if sky_fill_mask.any():
                        _, sky_near = distance_transform_edt(~sky_only, return_indices=True)
                        z_struct = np.where(sky_fill_mask, z_map[sky_near[0], sky_near[1]], z_struct)
                        rem_flt = flt_k & (~sky_fill_mask)
                        if rem_flt.any() and fill_src.any():
                            _, nearest = distance_transform_edt(~fill_src, return_indices=True)
                            z_struct = np.where(rem_flt, z_map[nearest[0], nearest[1]], z_struct)
                    elif fill_src.any():
                        _, nearest = distance_transform_edt(~fill_src, return_indices=True)
                        z_struct = np.where(flt_k, z_map[nearest[0], nearest[1]], z_struct)
                elif fill_src.any():
                    _, nearest = distance_transform_edt(~fill_src, return_indices=True)
                    z_struct = np.where(flt_k, z_map[nearest[0], nearest[1]], z_struct)
            elif fill_src.any():
                _, nearest = distance_transform_edt(~fill_src, return_indices=True)
                z_struct = np.where(flt_k, z_map[nearest[0], nearest[1]], z_struct)
            else:
                z_struct = np.where(flt_k, 0, z_struct)

            # Hero-protected non-background EDT fill: inside each declared hero bbox, when an applique pixel belongs
            # to a contiguous non-background hero cluster containing substantial non-bg structural backing (z >= 2,
            # >= 15% border contact, e.g. Burgundy bauble base silhouettes at z=3 — NEVER incidental 1-2px horizon touches!),
            # fill strictly from the hero cluster's own non-bg backing plane rather than sky!
            # Exclude sky_fill_mask_k when the candidate backing plane is a landform/canyon/river plane so floating sky
            # balloons with terracotta/sage chevron accents NEVER force canyon/river sheets into duplicate sky balloons!
            if is_applique[k] and all_hero_boxes_in:
                non_bg_struct_below = fill_src & (~is_bg_struct_px) & (z_map >= 2)
                if non_bg_struct_below.any():
                    for hy0, hx0, hy1, hx1 in all_hero_boxes_in:
                        sub_flt = flt_k[hy0:hy1, hx0:hx1]
                        if not sub_flt.any():
                            continue
                        sub_nb_struct = non_bg_struct_below[hy0:hy1, hx0:hx1]
                        if not sub_nb_struct.any():
                            continue
                        sub_cluster_fg = non_bg_fg_in[hy0:hy1, hx0:hx1]
                        n_hc, hlbl = cv2.connectedComponents(sub_cluster_fg.astype(np.uint8), connectivity=8)
                        sub_z_map = z_map[hy0:hy1, hx0:hx1]
                        sub_z_struct = z_struct[hy0:hy1, hx0:hx1]
                        sub_sky_flt = sky_fill_mask_k[hy0:hy1, hx0:hx1]
                        for hcid in range(1, n_hc):
                            cm = hlbl == hcid
                            cm_flt = cm & sub_flt
                            if not cm_flt.any():
                                continue
                            cm_nb_s = cm & sub_nb_struct
                            if int(cm_nb_s.sum()) < max(16, int(round(0.12 * float(cm_flt.sum())))):
                                continue
                            vals_s, cnts_s = np.unique(sub_z_map[cm_nb_s], return_counts=True)
                            tot_s = float(cnts_s.sum())
                            # Prefer the highest non-bg structural plane d < k carrying >= 20% of this hero cluster's
                            # non-bg structural pixels (so z=3 bauble backing beats incidental z=2 pine edge touches!).
                            dom_d = int(vals_s[int(np.argmax(cnts_s))])
                            for dv, dc in sorted(zip(vals_s.tolist(), cnts_s.tolist()), reverse=True):
                                if float(dc) / max(tot_s, 1.0) >= 0.20:
                                    dom_d = int(dv)
                                    break
                            if sub_sky_flt.any() and 0 <= dom_d < n_planes:
                                dom_role = str(z_planes[dom_d].get("role") or "")
                                if _LANDFORM_OR_BG_ROLE_RE.search(dom_role):
                                    cm_flt = cm_flt & (~sub_sky_flt)
                                    if not cm_flt.any():
                                        continue
                            dom_src = cm_nb_s & (sub_z_map == dom_d)
                            if dom_src.any():
                                _, h_near = distance_transform_edt(~dom_src, return_indices=True)
                                sub_z_struct = np.where(cm_flt, sub_z_map[h_near[0], h_near[1]], sub_z_struct)
                        z_struct[hy0:hy1, hx0:hx1] = sub_z_struct

            # For sturdy centered_foam_hero pieces (e.g. a boat hull or cabin straddling multiple ocean/sky bands),
            # provide ONE flat coplanar backing landing pad (inset 1.0 mm strictly inside the opaque hero silhouette!)
            # connected to the highest bordering structural plane < k so foam tape lands on a single flat sheet (sp=1)
            # instead of getting sliced into narrow un-tapable strips across a multi-layer staircase!
            if is_centered_hero[k] and fill_src.any():
                # Compute the kept centered hero silhouette (including hidden occluded bridges behind z > k) first
                # so dom_host matches the highest structural sheet < k that will actually touch or back kept_k!
                plane_zi_ch = int(z_planes[k].get("z_idx", k))
                kept_k = _filter_centered_foam_hero_sheet(
                    flt_k,
                    ppm_eff,
                    occ_above=(z_map > k) & fg_mask,
                    glow_protect_mask=glow_z0_in,
                    is_explicit_centered=is_explicit_centered_plane[k],
                    pad_px=0,
                    hero_boxes=hero_boxes_in_by_z.get(plane_zi_ch),
                )
                ring_k = (cv2.dilate(kept_k.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0) & (~kept_k) & fg_mask
                if kept_k.any() and ring_k.any():
                    total_ring = float(ring_k.sum())
                    total_kept = float(kept_k.sum())
                    dom_host = -1
                    best_cnt = 0
                    # Prefer the highest structural plane j_h < k that either backs >= 10% of kept_k
                    # (e.g. via z_struct >= j_h under an overlapping upper layer) OR borders >= 12% of kept_k.
                    for j_h in range(k - 1, -1, -1):
                        if is_applique[j_h] or is_centered_hero[j_h]:
                            continue
                        back_j = int((kept_k & (z_struct >= j_h)).sum()) if j_h > 0 else 0
                        ring_j = int((ring_k & (z_struct >= j_h)).sum()) if j_h > 0 else int((ring_k & (z_map == 0)).sum())
                        if j_h > 0 and (
                            back_j >= max(12, int(round(0.10 * total_kept)))
                            or ring_j >= max(12, int(round(0.12 * total_ring)))
                        ):
                            dom_host = j_h
                            break
                        cnt_j = int((ring_k & (z_map == j_h)).sum())
                        if cnt_j > best_cnt:
                            best_cnt = cnt_j
                            dom_host = j_h
                    if dom_host > 0:
                        # Only place coplanar foam landing pads inside >=4.4 mm-wide sturdy hero body masses
                        # (where >=4.0x4.0 mm foam pads actually fit!), NEVER up inside slender <4.4 mm antlers/legs/spires!
                        r_pad = max(1, int(round(0.6 * ppm_eff)))
                        k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pad + 1, 2 * r_pad + 1))
                        r_foam_body = max(2, int(round(2.2 * ppm_eff)))
                        k_foam_body = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_foam_body + 1, 2 * r_foam_body + 1))
                        r_foam_exp = max(1, int(round(1.1 * ppm_eff)))
                        k_foam_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_foam_exp + 1, 2 * r_foam_exp + 1))
                        hero_body_seed = cv2.erode(kept_k.astype(np.uint8), k_foam_body) > 0
                        if hero_body_seed.any():
                            hero_core = (cv2.dilate(hero_body_seed.astype(np.uint8), k_foam_exp) > 0) & (cv2.erode(kept_k.astype(np.uint8), k_pad) > 0)
                        else:
                            hero_core = cv2.erode(kept_k.astype(np.uint8), k_pad) > 0
                        dom_touch = (cv2.dilate((ring_k & (z_struct >= dom_host)).astype(np.uint8), k_pad) > 0) & kept_k & hero_core
                        # Open a clean +1.0 mm backlit clearance aperture in z_struct behind enclosed z=0 glowing
                        # windows (tucked strictly inside kept_k) so lower backing sheets never peek into lit windows!
                        glow_clear = glow_z0_in
                        if glow_z0_in.any():
                            r_gc = max(2, int(round(1.0 * ppm_eff)))
                            k_gc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_gc + 1, 2 * r_gc + 1))
                            enclosed_glow = glow_z0_in & binary_fill_holes(kept_k)
                            if enclosed_glow.any():
                                glow_win_ap = (cv2.dilate(enclosed_glow.astype(np.uint8), k_gc) > 0) & binary_fill_holes(kept_k)
                                glow_clear = glow_z0_in | glow_win_ap
                                z_struct = np.where(glow_win_ap, 0, z_struct)
                        landing_pad = (hero_core | dom_touch) & (~glow_clear)
                        if landing_pad.any():
                            z_struct = np.where(landing_pad, np.maximum(z_struct, dom_host), z_struct)

    if amodal_res.get("enabled") and amodal_completed_masks:
        for m_am in range(1, n_planes):
            if not _is_amodal_protected_k(m_am):
                continue
            am_m_in = amodal_completed_masks.get(m_am)
            if isinstance(am_m_in, np.ndarray) and am_m_in.shape == (in_h_px, in_w_px) and am_m_in.any():
                ap_m_in = _ap_mask_for_k_in(m_am)
                restore_am = (am_m_in > 0) & fg_mask & (~ap_m_in) & (z_struct < m_am)
                if restore_am.any():
                    z_struct = np.where(restore_am, m_am, z_struct)

    border_ring = np.zeros((full_h, full_w), dtype=bool)
    if is_framed and pad_px > 0:
        border_ring[:pad_px, :] = border_ring[-pad_px:, :] = True
        border_ring[:, :pad_px] = border_ring[:, -pad_px:] = True

    masks: List[np.ndarray] = [np.zeros((full_h, full_w), dtype=bool) for _ in range(n_planes)]
    masks[0] = np.ones((full_h, full_w), dtype=bool) if is_framed else fg_mask.copy()

    frame_rec_plan = plan.get("frame_recommendation") if isinstance(plan.get("frame_recommendation"), dict) else {}
    active_frame_shape = str(
        plan.get("active_frame_shape") or frame_rec_plan.get("shape") or ""
    ).strip().lower() or None

    for k_ch in range(1, n_planes):
        if not is_centered_hero[k_ch]:
            continue
        ch_in = (z_map == k_ch) & fg_mask
        if int(ch_in.sum()) < 200:
            continue
        n_ch, lbl_ch, st_ch, _ = cv2.connectedComponentsWithStats(ch_in.astype(np.uint8), connectivity=8)
        if n_ch <= 1:
            continue
        best_ch = 1 + int(np.argmax([int(st_ch[ci, cv2.CC_STAT_AREA]) for ci in range(1, n_ch)]))
        ch_box = (
            max(0, int(st_ch[best_ch, cv2.CC_STAT_TOP]) + pad_px - 4),
            max(0, int(st_ch[best_ch, cv2.CC_STAT_LEFT]) + pad_px - 4),
            min(full_h, int(st_ch[best_ch, cv2.CC_STAT_TOP] + st_ch[best_ch, cv2.CC_STAT_HEIGHT]) + pad_px + 4),
            min(full_w, int(st_ch[best_ch, cv2.CC_STAT_LEFT] + st_ch[best_ch, cv2.CC_STAT_WIDTH]) + pad_px + 4),
        )
        pzi_ch = int(z_planes[k_ch].get("z_idx", k_ch))
        if ch_box not in hero_boxes_by_z.get(pzi_ch, ()):
            hero_boxes_by_z.setdefault(pzi_ch, []).append(ch_box)
        if ch_box not in all_hero_boxes_full:
            all_hero_boxes_full.append(ch_box)

    raw_mp_meta: Dict[int, List[Dict[str, Any]]] = {}
    z_map_full_am = np.full((full_h, full_w), -1, dtype=np.int32)
    z_map_full_am[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = np.where(fg_mask, z_map, -1)

    def _build_occ_above_k_full(cur_k: int) -> np.ndarray:
        occ_ab = np.zeros((full_h, full_w), dtype=bool)
        for up in range(cur_k + 1, n_planes):
            if masks[up].any():
                occ_ab |= masks[up]
            else:
                am_up = amodal_completed_masks.get(up)
                if isinstance(am_up, np.ndarray) and am_up.shape == (in_h_px, in_w_px) and am_up.any():
                    occ_ab[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] |= (am_up > 0) & fg_mask
                else:
                    occ_ab |= (z_map_full_am == up)
        return occ_ab

    # First build all structural and applique sheets so top-down centered heroes see exact upper sheet geometry.
    for k in range(1, n_planes):
        if is_centered_hero[k]:
            continue
        plane_zi = int(z_planes[k].get("z_idx", k))
        back_k = backing_in_by_z.get(plane_zi)
        t_ap_k_in = _ap_mask_for_k_in(k)
        t_ap_k_full = _ap_mask_for_k_full(k)
        is_am_prot_k = _is_amodal_protected_k(k)
        am_k_in = amodal_completed_masks.get(k) if (is_am_prot_k and isinstance(amodal_completed_masks.get(k), np.ndarray)) else None
        canvas = np.zeros((full_h, full_w), dtype=bool)
        if is_applique[k]:
            if k in dual_centered_hero_in:
                dual_m_in, dual_pcs_in = dual_centered_hero_in[k]
                if t_ap_k_in.any():
                    dual_m_in = dual_m_in & (~t_ap_k_in)
                canvas[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = dual_m_in
                full_pcs: List[Dict[str, Any]] = []
                for pc in dual_pcs_in:
                    pc_f = dict(pc)
                    cx_f = float(pc["centroid_px"][0]) + float(pad_px)
                    cy_f = float(pc["centroid_px"][1]) + float(pad_px)
                    bx0, by0, bw, bh = [int(v) for v in pc["bbox_px"]]
                    pc_f["centroid_px"] = [round(cx_f, 1), round(cy_f, 1)]
                    pc_f["centroid_mm"] = [round(cx_f / max(ppm_eff, 1e-6), 2), round(cy_f / max(ppm_eff, 1e-6), 2)]
                    pc_f["bbox_px"] = [bx0 + pad_px, by0 + pad_px, bw, bh]
                    full_pcs.append(pc_f)
                masks[k] = canvas
                raw_mp_meta[k] = full_pcs
            else:
                if am_k_in is not None and am_k_in.shape == (in_h_px, in_w_px) and am_k_in.any():
                    in_app_k = (am_k_in > 0) & fg_mask
                else:
                    in_app_k = (z_map == k) & fg_mask
                if back_k is not None:
                    in_app_k = (in_app_k | back_k) & fg_mask
                if t_ap_k_in.any():
                    in_app_k = in_app_k & (~t_ap_k_in)
                # Solid backed nested appliques: fill enclosed interior holes covered >= 85% by strictly HIGHER layers
                # (z_map > k, e.g. gold medallion on red bauble or white starburst on gold medallion) while preserving
                # every true open cutout loop/aperture (bow loops, cap eyelets) where lower layers (z_map < k) show through!
                if in_app_k.any() and k + 1 < n_planes:
                    holes_ak = binary_fill_holes(in_app_k) & (~in_app_k) & fg_mask & (~t_ap_k_in)
                    if holes_ak.any():
                        max_nest_px = int(round(0.35 * float(in_h_px * in_w_px)))
                        nh_ak, hlbl_ak, hst_ak, _ = cv2.connectedComponentsWithStats(holes_ak.astype(np.uint8), connectivity=8)
                        for hid_a in range(1, nh_ak):
                            ha_px = int(hst_ak[hid_a, cv2.CC_STAT_AREA])
                            if ha_px <= 0 or ha_px > max_nest_px:
                                continue
                            h_m = hlbl_ak == hid_a
                            if float((z_map[h_m] > k).sum()) >= 0.85 * float(ha_px):
                                in_app_k = in_app_k | h_m
                canvas[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = in_app_k
                is_asm_part_k = _is_any_assembly_part_k(k)
                occ_above_app_k = _build_occ_above_k_full(k) if is_asm_part_k else None
                filtered, pieces = _filter_applique_sheet(
                    canvas,
                    ppm_eff,
                    glow_protect_mask=glow_z0_full,
                    is_framed=is_framed,
                    frame_shape=active_frame_shape,
                    w_mm=wf,
                    h_mm=hf,
                    plane_z_idx=plane_zi,
                    hero_boxes_by_z=hero_boxes_by_z,
                    lab_full=lab_full,
                    own_lab=pal_lab[k],
                    hero_labs_by_z=hero_labs_by_z,
                    valid_in_full=valid_in_full,
                    occ_above_mask=occ_above_app_k,
                    is_amodal_assembly=is_asm_part_k,
                    true_aperture_mask=(t_ap_k_full if t_ap_k_full.any() else None),
                )
                masks[k] = filtered
                raw_mp_meta[k] = pieces
        else:
            in_struct_k = (z_struct >= k) & fg_mask
            if am_k_in is not None and am_k_in.shape == (in_h_px, in_w_px) and am_k_in.any():
                in_struct_k = in_struct_k | ((am_k_in > 0) & fg_mask)
            if back_k is not None:
                in_struct_k = (in_struct_k | back_k) & fg_mask
            if t_ap_k_in.any():
                in_struct_k = in_struct_k & (~t_ap_k_in)
            # On frameless non-cumulative die-cuts (e.g. camper ornament), prevent intermediate hero sheet k >= 2
            # (like palm tree) from extending under distant unrelated upper hero islands (like white wave foam on deep
            # navy wave) when those upper islands don't touch sheet k's own pixels and sit inside another hero bbox!
            if (not is_framed) and (not diecut_cumulative_mode) and k >= 2 and all_hero_boxes_in:
                own_k_in = (z_struct == k) & fg_mask
                if am_k_in is not None and am_k_in.shape == (in_h_px, in_w_px) and am_k_in.any():
                    own_k_in = own_k_in | ((am_k_in > 0) & fg_mask)
                if own_k_in.any():
                    own_hbs_in = list(hero_boxes_in_by_z.get(plane_zi) or ())
                    other_hbs_in = [hb for hb in all_hero_boxes_in if hb not in own_hbs_in]
                    if other_hbs_in:
                        other_hm_in = np.zeros_like(fg_mask, dtype=bool)
                        for hy0, hx0, hy1, hx1 in other_hbs_in:
                            other_hm_in[hy0:hy1, hx0:hx1] = True
                        for hy0, hx0, hy1, hx1 in own_hbs_in:
                            other_hm_in[hy0:hy1, hx0:hx1] = False
                        above_only = in_struct_k & (~own_k_in) & (~(back_k if back_k is not None else np.zeros_like(fg_mask)))
                        if above_only.any() and other_hm_in.any():
                            dil_own = cv2.dilate(own_k_in.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
                            n_ab, ab_lbl, ab_st, _ = cv2.connectedComponentsWithStats(above_only.astype(np.uint8), connectivity=8)
                            n_pre_in = int(cv2.connectedComponents(in_struct_k.astype(np.uint8), connectivity=8)[0] - 1)
                            for ab_id in range(1, n_ab):
                                ab_c = ab_lbl == ab_id
                                if (ab_c & dil_own).any():
                                    continue
                                ab_px = max(1, int(ab_st[ab_id, cv2.CC_STAT_AREA]))
                                if int((ab_c & other_hm_in).sum()) >= max(16, int(round(0.40 * float(ab_px)))):
                                    cand_rm = in_struct_k & (~ab_c)
                                    if cand_rm.any() and int(cv2.connectedComponents(cand_rm.astype(np.uint8), connectivity=8)[0] - 1) <= max(1, n_pre_in):
                                        in_struct_k = cand_rm
            if is_framed and k >= 2:
                in_struct_k = _weld_near_bezel_framing_seams(in_struct_k, ppm_eff)
                if t_ap_k_in.any():
                    in_struct_k = in_struct_k & (~t_ap_k_in)
            canvas[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = in_struct_k
            if is_framed:
                canvas |= border_ring
            masks[k] = canvas

    # Next build centered_foam_hero sheets TOP-DOWN so behind hero sheets extend solidly behind exact realized
    # front overlapping hero/structural layers (0 ragged diagonal slots, 0 missing chimneys, 0 Z-cliffs, 0 corner struts!).
    for k in range(n_planes - 1, 0, -1):
        if not is_centered_hero[k]:
            continue
        plane_zi = int(z_planes[k].get("z_idx", k))
        back_k = backing_in_by_z.get(plane_zi)
        t_ap_k_in = _ap_mask_for_k_in(k)
        t_ap_k_full = _ap_mask_for_k_full(k)
        is_am_prot_k = _is_amodal_protected_k(k)
        am_k_in = amodal_completed_masks.get(k) if (is_am_prot_k and isinstance(amodal_completed_masks.get(k), np.ndarray)) else None
        if am_k_in is not None and am_k_in.shape == (in_h_px, in_w_px) and am_k_in.any():
            in_ch_k = (am_k_in > 0) & fg_mask
        else:
            in_ch_k = (z_map == k) & fg_mask
        if back_k is not None:
            in_ch_k = (in_ch_k | back_k) & fg_mask
        if t_ap_k_in.any():
            in_ch_k = in_ch_k & (~t_ap_k_in)
        canvas = np.zeros((full_h, full_w), dtype=bool)
        canvas[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = in_ch_k
        occ_above_k = np.zeros((full_h, full_w), dtype=bool)
        front_centered_k = np.zeros((full_h, full_w), dtype=bool)
        for up in range(k + 1, n_planes):
            if is_applique[up]:
                continue
            occ_above_k |= masks[up]
            if is_centered_hero[up]:
                front_centered_k |= masks[up]
        z_map_full = np.full((full_h, full_w), -1, dtype=np.int32)
        z_map_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = np.where(fg_mask, z_map, -1)
        contrast_prot_k = np.zeros((full_h, full_w), dtype=bool)
        if k >= 2:
            for d_c in range(1, k):
                if float(np.linalg.norm(pal_lab[k] - pal_lab[d_c])) >= 22.0:
                    contrast_prot_k |= (z_map_full == d_c)
            if contrast_prot_k.any() and hero_boxes_by_z.get(plane_zi):
                hb_u = np.zeros((full_h, full_w), dtype=bool)
                for hy0, hx0, hy1, hx1 in hero_boxes_by_z.get(plane_zi) or ():
                    hb_u[max(0, hy0):min(full_h, hy1), max(0, hx0):min(full_w, hx1)] = True
                contrast_prot_k &= hb_u
            elif not hero_boxes_by_z.get(plane_zi):
                contrast_prot_k[:] = False
        masks[k] = _filter_centered_foam_hero_sheet(
            canvas,
            ppm_eff,
            occ_above=occ_above_k if occ_above_k.any() else None,
            front_centered_mask=front_centered_k if front_centered_k.any() else None,
            glow_protect_mask=glow_z0_full,
            contrast_protect_mask=contrast_prot_k if contrast_prot_k.any() else None,
            is_explicit_centered=is_explicit_centered_plane[k],
            pad_px=pad_px,
            hero_boxes=hero_boxes_by_z.get(plane_zi),
            true_aperture_mask=(t_ap_k_full if t_ap_k_full.any() else None),
        )

    # Resolve structural sheets TOP-DOWN so occ_above reflects finalized upper sheets and any dropped non-hero
    # island (e.g. detached white wave foam pruned from L05) is cleanly reassigned to its lowest-Delta-E physically
    # touching lower layer BEFORE unrelated intermediate sheets (e.g. L02 Meadow Green) ever see or bridge to it!
    z_struct_full = np.full((full_h, full_w), -1, dtype=np.int32)
    z_struct_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = np.where(fg_mask, z_struct, -1)
    detached_by_k: Dict[int, Tuple[np.ndarray, List[Dict[str, Any]], bool]] = {}
    p2_eff = max(ppm_eff * ppm_eff, 1e-6)
    for k in range(n_planes - 1, 0, -1):
        if not is_applique[k] and not is_centered_hero[k]:
            plane_zi = int(z_planes[k].get("z_idx", k))
            z_own_k_full = (z_struct_full == k) & valid_in_full
            # Match declared hero boxes by BOTH exact target_z_idx AND spatial overlap (>=15% of hero bbox or >=100 mm^2)
            # so a structural hero backing plane (like z=3 Burgundy bauble bases when baubles have target_z_idx=4)
            # NEVER loses hero protection!
            boxes_k = list(hero_boxes_by_z.get(plane_zi) or ())
            mk_in_valid = masks[k] & valid_in_full
            for hb in all_hero_boxes_full:
                if hb in boxes_k:
                    continue
                hy0, hx0, hy1, hx1 = hb
                ov_px = int(mk_in_valid[hy0:hy1, hx0:hx1].sum())
                b_area = max(1, (hy1 - hy0) * (hx1 - hx0))
                if ov_px >= max(25, int(round(0.15 * float(b_area)))) or (float(ov_px) / p2_eff) >= 100.0:
                    boxes_k.append(hb)
            other_boxes_k = [hb for hb in all_hero_boxes_full if hb not in boxes_k]
            t_ap_struct_k = _ap_mask_for_k_full(k)
            is_am_prot_s = _is_amodal_protected_k(k)
            b, pr, dr, det_mask = _resolve_structural_sheet(
                k,
                masks,
                pal_lab,
                is_applique,
                ppm_eff,
                is_framed,
                allow_multipiece_applique=allow_multipiece_applique,
                z_own_k_full=z_own_k_full,
                glow_protect_mask=(glow_z0_full if z0_is_glow else None),
                hero_boxes_k=boxes_k,
                other_hero_boxes_k=other_boxes_k if other_boxes_k else None,
                pad_px=pad_px,
                z_struct_full=z_struct_full,
                valid_in_full=valid_in_full,
                border_ring=(border_ring if is_framed else None),
                is_centered_hero=is_centered_hero,
                reassign_orphans=(not diecut_cumulative_mode),
                is_landform_role=bool(_LANDFORM_OR_BG_ROLE_RE.search(str(z_planes[k].get("role") or ""))),
                true_aperture_mask=(t_ap_struct_k if t_ap_struct_k.any() else None),
                amodal_protected=is_am_prot_s,
            )
            bridges_added += b
            islands_promoted += pr
            islands_dropped += dr
            if det_mask is not None and allow_multipiece_applique:
                is_asm_det_k = _is_any_assembly_part_k(k)
                occ_above_det_k = _build_occ_above_k_full(k) if is_asm_det_k else None
                det_filt, det_pieces = _filter_applique_sheet(
                    det_mask,
                    ppm_eff,
                    glow_protect_mask=glow_z0_full,
                    is_framed=is_framed,
                    frame_shape=active_frame_shape,
                    w_mm=wf,
                    h_mm=hf,
                    plane_z_idx=plane_zi,
                    hero_boxes_by_z=hero_boxes_by_z,
                    extra_own_hero_boxes=boxes_k,
                    lab_full=lab_full,
                    own_lab=pal_lab[k],
                    hero_labs_by_z=hero_labs_by_z,
                    valid_in_full=valid_in_full,
                    occ_above_mask=occ_above_det_k,
                    is_amodal_assembly=is_asm_det_k,
                    true_aperture_mask=(t_ap_struct_k if t_ap_struct_k.any() else None),
                )
                if det_pieces and sum(float(p.get("area_mm2", 0.0)) for p in det_pieces) >= 28.0:
                    det_area_mm2 = sum(float(p.get("area_mm2", 0.0)) for p in det_pieces)
                    struct_shell_vis_mm2 = float((masks[k][pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px]).sum()) / p2_eff
                    # If the structural plane detached almost completely (e.g. z=3 Burgundy bauble silhouettes leaving only border_ring),
                    # any real hero overlap marks it as a primary declared hero layer; for small secondary splits while the main
                    # structural sheet survives (e.g. 118 mm^2 pine leaf split off 8000 mm^2 pine boughs), require substantial hero overlap!
                    is_primary_detach = struct_shell_vis_mm2 < _MIN_VISIBLE_SHEET_MM2
                    det_has_hero = False
                    for y0, x0, y1, x1 in (boxes_k or all_hero_boxes_full):
                        ry0, ry1 = max(0, int(y0)), min(full_h, int(y1))
                        rx0, rx1 = max(0, int(x0)), min(full_w, int(x1))
                        ov_px = int(det_filt[ry0:ry1, rx0:rx1].sum())
                        b_area = max(1, (ry1 - ry0) * (rx1 - rx0))
                        if is_primary_detach:
                            if ov_px >= max(25, int(round(0.05 * float(b_area)))):
                                det_has_hero = True
                                break
                        else:
                            if det_area_mm2 >= 150.0 and ov_px >= max(int(round(0.15 * float(b_area))), int(round(100.0 * p2_eff))):
                                det_has_hero = True
                                break
                    # Never emit a duplicate sheet for a tiny non-hero terrain/cloud scrap (< 180 mm^2) OR for a
                    # landform/canyon sheet detaching a duplicate backing under/inside a sky-floating applique balloon!
                    sky_hull_all = binary_fill_holes(sky_fill_all) if sky_fill_all.any() else sky_fill_all
                    det_in = det_filt[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px]
                    det_in_sky_flt = bool(
                        sky_hull_all.any()
                        and float((det_in & sky_hull_all).sum()) >= 0.50 * max(1.0, float(det_in.sum()))
                    )
                    is_landform_k = bool(_LANDFORM_OR_BG_ROLE_RE.search(str(z_planes[k].get("role") or "")))
                    if (det_has_hero or is_primary_detach or det_area_mm2 >= 180.0) and not (
                        is_landform_k and (not is_primary_detach) and det_in_sky_flt
                    ):
                        detached_by_k[k] = (det_filt, det_pieces, det_has_hero)

    # After single-CC pruning finalized upper sheets, prevent multi-tone die-cut heroes (e.g. curling ocean wave)
    # from collapsing into a >88% single-color slab by carving cuttable dropped highlight curls down to a contrasting sheet!
    if (not is_framed) and (not allow_multipiece_applique) and n_planes >= 3:
        p2_h = max(ppm_eff * ppm_eff, 1e-6)
        min_curl_px = max(10, int(round(2.8 * p2_h)))
        z_map_f = np.full((full_h, full_w), -1, dtype=np.int32)
        z_map_f[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = np.where(fg_mask, z_map, -1)
        for hz, h_bxs in hero_boxes_by_z.items():
            tk = zidx_to_plane.get(int(hz))
            if tk is None or tk <= 0 or tk >= n_planes:
                continue
            occ_up = np.zeros((full_h, full_w), dtype=bool)
            for up in range(tk + 1, n_planes):
                occ_up |= masks[up]
            for hy0, hx0, hy1, hx1 in h_bxs:
                ry0, ry1 = max(0, hy0), min(full_h, hy1)
                rx0, rx1 = max(0, hx0), min(full_w, hx1)
                if ry1 <= ry0 or rx1 <= rx0:
                    continue
                roi_valid = valid_in_full[ry0:ry1, rx0:rx1]
                roi_tk = masks[tk][ry0:ry1, rx0:rx1] & (~occ_up[ry0:ry1, rx0:rx1]) & roi_valid
                tot_tk_area = int((masks[tk][ry0:ry1, rx0:rx1] & roi_valid).sum())
                if tot_tk_area < min_curl_px:
                    continue
                vis_share = float(roi_tk.sum()) / float(max(tot_tk_area, 1))
                if vis_share < 0.80:
                    continue
                sub_zm = z_map_f[ry0:ry1, rx0:rx1]
                dropped_hi = np.zeros_like(roi_tk, dtype=bool)
                for uz in range(tk + 1, n_planes):
                    if float(np.linalg.norm(pal_lab[uz] - pal_lab[tk])) >= 20.0:
                        dropped_hi |= (sub_zm == uz) & roi_tk
                if float(dropped_hi.sum()) / float(max(tot_tk_area, 1)) < 0.06:
                    continue
                n_dc, d_lbls, d_st, _ = cv2.connectedComponentsWithStats(dropped_hi.astype(np.uint8), connectivity=8)
                for cid in range(1, n_dc):
                    if int(d_st[cid, cv2.CC_STAT_AREA]) < min_curl_px:
                        continue
                    c_sub = d_lbls == cid
                    if _max_inscribed_width_mm(c_sub, ppm_eff) < 1.15:
                        continue
                    c_full = np.zeros((full_h, full_w), dtype=bool)
                    c_full[ry0:ry1, rx0:rx1] = c_sub
                    # Never carve away an outer contour rim (which chops curling wave tops into flat-topped slabs!)
                    ext_rim_tk = (cv2.dilate((~masks[tk]).astype(np.uint8), _K3) > 0) & masks[tk]
                    if int((c_full & ext_rim_tk).sum()) > int(round(0.12 * float(max(1, int(c_full.sum()))))):
                        continue
                    under_cands = [
                        d for d in range(tk - 1, 0, -1)
                        if float(pal_lab[d][0]) >= 78.0
                        and float(np.linalg.norm(pal_lab[d] - pal_lab[tk])) >= 20.0
                        and float((c_full & masks[d]).sum()) >= 0.85 * float(c_full.sum())
                    ]
                    if not under_cands:
                        continue
                    d_tgt = under_cands[0]
                    can_carve_all = True
                    for jc in range(d_tgt + 1, tk + 1):
                        rem_j = masks[jc] & (~c_full)
                        if not rem_j.any() or int(cv2.connectedComponents(rem_j.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                            can_carve_all = False
                            break
                    if can_carve_all:
                        for jc in range(d_tgt + 1, tk + 1):
                            masks[jc] = masks[jc] & (~c_full)

    # Re-verify >= 2.45 mm unbroken outer lateral rim on finalized banded patterned heroes (e.g. balloons after filtering)
    # expanding past incomplete hero boxes so BOTH primary and secondary balloons always close their side rims!
    if banded_rim_planes:
        p2_r2 = max(ppm_eff * ppm_eff, 1e-6)
        rim2_px = max(3, int(math.ceil(2.45 * ppm_eff)))
        vclose2_px = max(7, int(math.ceil(9.5 * ppm_eff)))
        k_vc2 = cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, rim2_px), vclose2_px))
        k_ri2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rim2_px + 1, 2 * rim2_px + 1))
        for hz, h_bxs in hero_boxes_by_z.items():
            tk = zidx_to_plane.get(int(hz))
            if tk is None or tk not in banded_rim_planes:
                continue
            full_tk2 = masks[tk] & valid_in_full
            n_ftk2, flbl2, fst2, _ = cv2.connectedComponentsWithStats(full_tk2.astype(np.uint8), connectivity=8)
            sig_all2 = [c for c in range(1, n_ftk2) if float(fst2[c, cv2.CC_STAT_AREA]) / p2_r2 >= 3.0]
            if len(sig_all2) < 2:
                continue
            cand_groups2: List[set] = []
            visited_cids2: set = set()
            for hy0, hx0, hy1, hx1 in h_bxs:
                ry0_h, ry1_h = max(0, hy0), min(full_h, hy1)
                rx0_h, rx1_h = max(0, hx0), min(full_w, hx1)
                if (ry1_h - ry0_h) < 12 or (rx1_h - rx0_h) < 12:
                    continue
                hit2 = set(np.unique(flbl2[ry0_h:ry1_h, rx0_h:rx1_h]).tolist()) & set(sig_all2)
                if hit2:
                    cand_groups2.append(hit2)
            is_balloon_r2 = "balloon" in str(z_planes[tk].get("role", "")).lower()
            if is_balloon_r2:
                for sc in sig_all2:
                    if int(fst2[sc, cv2.CC_STAT_WIDTH]) <= int(round(0.60 * float(full_w))):
                        cand_groups2.append({sc})
            tk_modified = False
            for grp2 in cand_groups2:
                if grp2 & visited_cids2:
                    continue
                expanded2 = set(grp2)
                changed2 = True
                while changed2:
                    changed2 = False
                    gx0 = min(int(fst2[c, cv2.CC_STAT_LEFT]) for c in expanded2)
                    gy0 = min(int(fst2[c, cv2.CC_STAT_TOP]) for c in expanded2)
                    gx1 = max(int(fst2[c, cv2.CC_STAT_LEFT]) + int(fst2[c, cv2.CC_STAT_WIDTH]) for c in expanded2)
                    gy1 = max(int(fst2[c, cv2.CC_STAT_TOP]) + int(fst2[c, cv2.CC_STAT_HEIGHT]) for c in expanded2)
                    gw = max(1, gx1 - gx0)
                    for c2 in sig_all2:
                        if c2 in expanded2:
                            continue
                        c2x0 = int(fst2[c2, cv2.CC_STAT_LEFT])
                        c2y0 = int(fst2[c2, cv2.CC_STAT_TOP])
                        c2w = int(fst2[c2, cv2.CC_STAT_WIDTH])
                        c2h = int(fst2[c2, cv2.CC_STAT_HEIGHT])
                        c2x1, c2y1 = c2x0 + c2w, c2y0 + c2h
                        if c2w > int(round(0.65 * float(full_w))) or c2h > int(round(0.65 * float(full_h))):
                            continue
                        v_gap = max(0, max(gy0, c2y0) - min(gy1, c2y1))
                        x_ov = min(gx1, c2x1) - max(gx0, c2x0)
                        if v_gap <= vclose2_px and x_ov >= int(round(0.35 * float(max(1, min(gw, c2w))))):
                            expanded2.add(c2)
                            changed2 = True
                if len(expanded2) < 2:
                    continue
                visited_cids2 |= expanded2
                pad_b2 = max(2, int(round(2.0 * ppm_eff)))
                ry0 = max(0, min(int(fst2[c, cv2.CC_STAT_TOP]) for c in expanded2) - pad_b2)
                rx0 = max(0, min(int(fst2[c, cv2.CC_STAT_LEFT]) for c in expanded2) - pad_b2)
                ry1 = min(full_h, max(int(fst2[c, cv2.CC_STAT_TOP]) + int(fst2[c, cv2.CC_STAT_HEIGHT]) for c in expanded2) + pad_b2)
                rx1 = min(full_w, max(int(fst2[c, cv2.CC_STAT_LEFT]) + int(fst2[c, cv2.CC_STAT_WIDTH]) for c in expanded2) + pad_b2)
                sub_v = valid_in_full[ry0:ry1, rx0:rx1]
                sub_sig = np.isin(flbl2[ry0:ry1, rx0:rx1], list(expanded2)).astype(np.uint8)
                v_cl = cv2.morphologyEx(sub_sig, cv2.MORPH_CLOSE, k_vc2) > 0
                if int(cv2.connectedComponents(v_cl.astype(np.uint8), connectivity=8)[0] - 1) >= len(expanded2):
                    continue
                er_c = cv2.erode(v_cl.astype(np.uint8), k_ri2, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
                occ_above_tk = np.zeros_like(sub_v, dtype=bool)
                for up_k in range(tk + 1, n_planes):
                    if float(np.linalg.norm(pal_lab[up_k] - pal_lab[tk])) >= 20.0:
                        occ_above_tk |= masks[up_k][ry0:ry1, rx0:rx1]
                lat_r = v_cl & (~er_c) & (~(sub_sig > 0)) & sub_v & (~occ_above_tk)
                if lat_r.any():
                    masks[tk][ry0:ry1, rx0:rx1][lat_r] = True
                    tk_modified = True
            if tk_modified and is_applique[tk]:
                # Refresh raw_mp_meta[tk] pieces after closing lateral rims
                _, new_pcs = _filter_applique_sheet(
                    masks[tk],
                    ppm_eff,
                    glow_protect_mask=glow_z0_full,
                    is_framed=is_framed,
                    frame_shape=active_frame_shape,
                    w_mm=wf,
                    h_mm=hf,
                    plane_z_idx=int(z_planes[tk].get("z_idx", tk)),
                    hero_boxes_by_z=hero_boxes_by_z,
                    lab_full=lab_full,
                    own_lab=pal_lab[tk],
                    hero_labs_by_z=hero_labs_by_z,
                    valid_in_full=valid_in_full,
                )
                if new_pcs:
                    raw_mp_meta[tk] = new_pcs

    if (not is_framed) and z0_is_glow and n_planes >= 2:
        m0_f = masks[0]
        m1_f = masks[1]
        if m0_f.any() and m1_f.any():
            r_halo = max(2, int(round(0.9 * ppm_eff)))
            k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_halo + 1, 2 * r_halo + 1))
            near_m1 = (cv2.dilate(m1_f.astype(np.uint8), k_halo) > 0) & (~m1_f)
            z0_real_full = np.zeros((full_h, full_w), dtype=bool)
            z0_real_full[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = (z_map == 0)
            stray_edge_halo = m0_f & near_m1 & (~z0_real_full)
            if stray_edge_halo.any():
                cand_m0 = m0_f & (~stray_edge_halo)
                if cand_m0.any() and int(cv2.connectedComponents(cand_m0.astype(np.uint8), connectivity=8)[0] - 1) == 1:
                    masks[0] = cand_m0

    # Prune 100%-occluded duplicate ghost sheets and empty/sub-28mm^2 applique layers using exact top-down visible interior area.
    occ_in = np.zeros((in_h_px, in_w_px), dtype=bool)
    vis_mm2 = [0.0] * n_planes
    for k in range(n_planes - 1, -1, -1):
        mk_in = masks[k][pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px]
        vis_mm2[k] = float((mk_in & (~occ_in)).sum()) / max(ppm_eff * ppm_eff, 1e-6)
        occ_in |= mk_in

    large_canvas_single_scrap_floor = 68.0 if (is_framed and wf >= 150.0 and hf >= 150.0) else 28.0
    hero_plane_set = {
        zidx_to_plane[hz]
        for hz, bxs in hero_boxes_by_z.items()
        if bxs and hz in zidx_to_plane
    }
    keep_idx = [0] + [
        k for k in range(1, n_planes)
        if (
            _is_amodal_protected_k(k)
            and bool(masks[k][pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px].any())
        )
        or (
            vis_mm2[k] >= (
                (large_canvas_single_scrap_floor if (len(raw_mp_meta.get(k) or ()) <= 1 and k not in hero_plane_set) else 28.0)
                if is_applique[k]
                else _MIN_VISIBLE_SHEET_MM2
            )
            and ((not is_applique[k]) or (bool(raw_mp_meta.get(k)) and sum(float(p.get("area_mm2", 0.0)) for p in raw_mp_meta[k]) >= 28.0))
        )
    ]
    keep_set = set(keep_idx)

    # When splitting k >= 2 into both a structural sheet and a detached hero applique pushes total layers past n_planes,
    # consolidate them into one FLAT_GLUE multi-piece sheet whenever lower structural sheets solidly support >= 98% of it.
    if is_framed and allow_multipiece_applique and (len(keep_set) + len(keep_set & set(detached_by_k.keys()))) > n_planes:
        z_map_f_cons = np.full((full_h, full_w), -1, dtype=np.int32)
        z_map_f_cons[pad_px:pad_px + in_h_px, pad_px:pad_px + in_w_px] = np.where(fg_mask, z_map, -1)
        for old_k in sorted(keep_set & set(detached_by_k.keys()), reverse=True):
            if old_k < 2:
                continue
            lower_struct = [j for j in keep_set if 1 <= j < old_k and (not is_applique[j]) and (not is_centered_hero[j])]
            if not lower_struct:
                continue
            det_mask, det_pieces, _det_hh = detached_by_k[old_k]
            occ_ab_k = np.zeros((full_h, full_w), dtype=bool)
            for up_k in range(old_k + 1, n_planes):
                if up_k in keep_set:
                    occ_ab_k |= masks[up_k]
                if up_k in detached_by_k:
                    occ_ab_k |= detached_by_k[up_k][0]
            own_or_occ = ((z_map_f_cons == old_k) | (masks[old_k] & occ_ab_k)) & valid_in_full
            cand_merged = own_or_occ | det_mask
            if not cand_merged.any():
                continue
            sup_below = np.zeros((full_h, full_w), dtype=bool)
            for j in lower_struct:
                sup_below |= masks[j]
            if float((cand_merged & sup_below).sum()) < 0.98 * float(cand_merged.sum()):
                continue
            plane_zi_c = int(z_planes[old_k].get("z_idx", old_k))
            t_ap_cons_k = _ap_mask_for_k_full(old_k)
            is_asm_cons_k = _is_any_assembly_part_k(old_k)
            occ_above_cons_k = _build_occ_above_k_full(old_k) if is_asm_cons_k else None
            merged_m, merged_pcs = _filter_applique_sheet(
                cand_merged,
                ppm_eff,
                glow_protect_mask=glow_z0_full,
                is_framed=is_framed,
                frame_shape=active_frame_shape,
                w_mm=wf,
                h_mm=hf,
                plane_z_idx=plane_zi_c,
                hero_boxes_by_z=hero_boxes_by_z,
                max_pieces=max(_MAX_APPLIQUE_PIECES, len(det_pieces) + 4),
                lab_full=lab_full,
                own_lab=pal_lab[old_k],
                hero_labs_by_z=hero_labs_by_z,
                valid_in_full=valid_in_full,
                occ_above_mask=occ_above_cons_k,
                is_amodal_assembly=is_asm_cons_k,
                true_aperture_mask=(t_ap_cons_k if t_ap_cons_k.any() else None),
            )
            if merged_pcs and sum(float(p.get("area_mm2", 0.0)) for p in merged_pcs) >= 28.0:
                masks[old_k] = merged_m
                is_applique[old_k] = True
                raw_mp_meta[old_k] = merged_pcs
                detached_by_k.pop(old_k, None)
                if (len(keep_set) + len(keep_set & set(detached_by_k.keys()))) <= n_planes:
                    break

    # CRITICAL: NEVER discard non-empty detached_by_k[old_k] even when old_k's structural border shell had vis_mm2 == 0!
    all_emit_idx = sorted(keep_set | set(detached_by_k.keys()))

    # Build output lists, emitting detached hero/applique layers in exact z-order (even when structural shell was pruned).
    out_masks: List[np.ndarray] = []
    out_colors: List[str] = []
    out_applique: List[bool] = []
    out_centered: List[bool] = []
    out_planes: List[Dict[str, Any]] = []
    out_layer_metadata: List[Dict[str, Any]] = []
    multipiece_layers: List[Dict[str, Any]] = []
    old_to_new: Dict[int, int] = {}
    plane_old_to_new: Dict[int, int] = {}

    def _build_plane_meta(src_old_k: int, new_li: int, det_role_override: Optional[str] = None) -> Dict[str, Any]:
        base_m = dict(amodal_meta_by_plane[src_old_k]) if 0 <= src_old_k < len(amodal_meta_by_plane) else {}
        zp_m = z_planes[src_old_k]
        base_m["layer_idx"] = int(new_li)
        base_m["z_idx"] = int(zp_m.get("z_idx", src_old_k))
        base_m["role"] = str(det_role_override or zp_m.get("role", f"layer_{new_li}"))
        base_m["swatch_name"] = str(zp_m.get("swatch_name", colors[src_old_k]))
        base_m["swatch_hex"] = colors[src_old_k]
        return base_m

    for old_k in all_emit_idx:
        raw_z = z_planes[old_k].get("z_idx")
        if old_k in keep_set:
            new_i = len(out_masks)
            old_to_new[old_k] = new_i
            plane_old_to_new[old_k] = new_i
            if isinstance(raw_z, int) and not isinstance(raw_z, bool):
                old_to_new.setdefault(raw_z, new_i)
            out_masks.append(masks[old_k])
            out_colors.append(colors[old_k])
            out_applique.append(is_applique[old_k])
            out_centered.append(is_centered_hero[old_k])
            out_planes.append(z_planes[old_k])
            out_layer_metadata.append(_build_plane_meta(old_k, new_i))
            if is_applique[old_k] and raw_mp_meta.get(old_k):
                mp_entry: Dict[str, Any] = {
                    "layer_idx": new_i,
                    "z_idx": int(z_planes[old_k].get("z_idx", old_k)),
                    "role": str(z_planes[old_k].get("role", f"applique_{new_i}")),
                    "swatch_name": str(z_planes[old_k].get("swatch_name", out_colors[new_i])),
                    "swatch_hex": out_colors[new_i],
                    "bonding": "FLAT_GLUE",
                    "piece_count": len(raw_mp_meta[old_k]),
                    "pieces": raw_mp_meta[old_k],
                }
                if old_k in dual_centered_hero_in:
                    mp_entry["contains_declared_hero"] = True
                    mp_entry["is_dual_hero_applique"] = True
                    mp_entry["hero_piece_target"] = len(raw_mp_meta[old_k])
                elif all_hero_boxes_full and any(
                    int(masks[old_k][max(0, y0):min(full_h, y1), max(0, x0):min(full_w, x1)].sum()) >= 25
                    for y0, x0, y1, x1 in (hero_boxes_by_z.get(int(z_planes[old_k].get("z_idx", old_k))) or ())
                ):
                    mp_entry["contains_declared_hero"] = True
                multipiece_layers.append(mp_entry)
        if old_k in detached_by_k:
            det_mask, det_pieces, det_has_hero = detached_by_k[old_k]
            det_i = len(out_masks)
            if old_k not in keep_set:
                old_to_new[old_k] = det_i
                plane_old_to_new[old_k] = det_i
                if isinstance(raw_z, int) and not isinstance(raw_z, bool):
                    old_to_new.setdefault(raw_z, det_i)
            out_masks.append(det_mask)
            out_colors.append(colors[old_k])
            out_applique.append(True)
            out_centered.append(False)
            det_role = (
                str(z_planes[old_k].get("role", f"layer_{old_k}"))
                if old_k not in keep_set
                else f"{z_planes[old_k].get('role', f'layer_{old_k}')}_applique"
            )
            out_planes.append({
                **z_planes[old_k],
                "role": det_role,
            })
            out_layer_metadata.append(_build_plane_meta(old_k, det_i, det_role_override=det_role))
            multipiece_layers.append({
                "layer_idx": det_i,
                "z_idx": int(z_planes[old_k].get("z_idx", old_k)),
                "role": det_role,
                "swatch_name": str(z_planes[old_k].get("swatch_name", colors[old_k])),
                "swatch_hex": colors[old_k],
                "bonding": "FLAT_GLUE",
                "piece_count": len(det_pieces),
                "pieces": det_pieces,
                "contains_declared_hero": bool(det_has_hero),
            })

    def _meta_is_amodal_protected(meta_d: Dict[str, Any]) -> bool:
        return bool(meta_d.get("amodal_completed")) or str(meta_d.get("support_mode") or "") in ("amodal_base", "occluded_subpart")

    # Deduplicate any consecutive identical masks so duplicate_layers == 0 always holds
    # (exempting active amodal_completed / amodal_base / occluded_subpart assembly layers).
    changed_dup = True
    while changed_dup and len(out_masks) > 1:
        changed_dup = False
        for i in range(1, len(out_masks)):
            if out_masks[i].shape == out_masks[i - 1].shape and not np.any((out_masks[i] > 0) ^ (out_masks[i - 1] > 0)):
                if _meta_is_amodal_protected(out_layer_metadata[i]) or _meta_is_amodal_protected(out_layer_metadata[i - 1]):
                    continue
                drop_i = (i - 1) if (i - 1) > 0 else i
                keep_pos = [idx for idx in range(len(out_masks)) if idx != drop_i]
                pos_remap = {old_pos: new_pos for new_pos, old_pos in enumerate(keep_pos)}
                fallback_pos = pos_remap.get(drop_i + 1, pos_remap.get(drop_i - 1, 0))
                out_masks = [out_masks[idx] for idx in keep_pos]
                out_colors = [out_colors[idx] for idx in keep_pos]
                out_applique = [out_applique[idx] for idx in keep_pos]
                out_centered = [out_centered[idx] for idx in keep_pos]
                out_planes = [out_planes[idx] for idx in keep_pos]
                out_layer_metadata = [out_layer_metadata[idx] for idx in keep_pos]
                new_mp: List[Dict[str, Any]] = []
                for mp in multipiece_layers:
                    old_li = int(mp["layer_idx"])
                    if old_li == drop_i:
                        continue
                    mp_c = dict(mp)
                    mp_c["layer_idx"] = pos_remap[old_li]
                    new_mp.append(mp_c)
                multipiece_layers = new_mp
                old_to_new = {
                    ok: pos_remap.get(ov, fallback_pos)
                    for ok, ov in old_to_new.items()
                }
                plane_old_to_new = {
                    ok: pos_remap.get(ov, fallback_pos)
                    for ok, ov in plane_old_to_new.items()
                }
                changed_dup = True
                break

    remapped_meta: List[Dict[str, Any]]
    remapped_assemblies: List[Dict[str, Any]] = []
    remapped_support_indices: Dict[int, int] = {}
    if amodal_res.get("enabled"):
        r_meta, remapped_assemblies, remapped_support_indices = remap_layer_metadata_and_assemblies(
            amodal_meta_by_plane,
            amodal_res.get("object_assemblies") or [],
            plane_old_to_new,
            support_layer_indices=amodal_res.get("support_layer_indices"),
        )
        remapped_meta = []
        for idx_o, cur_m in enumerate(out_layer_metadata):
            merged_m = dict(cur_m)
            merged_m["layer_idx"] = idx_o
            if idx_o < len(r_meta) and isinstance(r_meta[idx_o], dict):
                for mk in ("amodal_completed", "support_mode", "parent_z_idx", "support_layer_idx", "assembly_ids", "part_role"):
                    if mk in r_meta[idx_o]:
                        merged_m[mk] = r_meta[idx_o][mk]
                    elif mk in merged_m and mk in ("support_layer_idx", "parent_z_idx"):
                        merged_m.pop(mk, None)
            remapped_meta.append(merged_m)
        if not remapped_support_indices:
            remapped_support_indices = resolve_support_layer_indices(
                remapped_meta, object_assemblies=remapped_assemblies
            )
    else:
        remapped_meta = []
        for idx_o, cur_m in enumerate(out_layer_metadata):
            mc = dict(cur_m)
            mc["layer_idx"] = idx_o
            remapped_meta.append(mc)

    amodal_protected_indices = [
        idx_o
        for idx_o, m_d in enumerate(remapped_meta)
        if _meta_is_amodal_protected(m_d)
    ]
    out_true_aperture_bboxes: List[Dict[str, Any]] = []
    for rec in (amodal_res.get("true_aperture_bboxes_px") or []):
        if not isinstance(rec, dict):
            continue
        bpx = rec.get("bbox_px")
        if not isinstance(bpx, (list, tuple)) or len(bpx) != 4:
            continue
        y0_a, x0_a, y1_a, x1_a = [int(v) for v in bpx]
        old_rz = int(rec.get("reveals_z_idx", 0))
        new_rz = int(plane_old_to_new.get(old_rz, old_to_new.get(old_rz, 0)))
        if new_rz >= len(out_masks):
            new_rz = 0
        rec_out = dict(rec)
        rec_out["bbox_px"] = [x0_a + pad_px, y0_a + pad_px, x1_a + pad_px, y1_a + pad_px]
        rec_out["coord_order"] = "xyxy"
        rec_out["reveals_z_idx"] = new_rz
        out_true_aperture_bboxes.append(rec_out)

    bondings = _assign_bondings(out_masks, out_applique, ppm_eff, is_framed, is_centered_hero=out_centered)
    pen_layers: List[Dict[str, Any]] = []
    pen_oob_vertices = 0
    if enable_pen_accents:
        # Remap plan pen_accents plane_z_idx into post-pruning output layer indices.
        remapped_pen_accents: List[Dict[str, Any]] = []
        for a in (plan.get("pen_accents") or []):
            if not isinstance(a, dict) or a.get("plane_z_idx") is None:
                continue
            try:
                oz = int(a["plane_z_idx"])
            except (TypeError, ValueError):
                continue
            if oz in old_to_new:
                ac = dict(a)
                ac["plane_z_idx"] = old_to_new[oz]
                remapped_pen_accents.append(ac)

        pen_layers, pen_oob_vertices = _extract_safe_pen_layers(
            thin_strokes_in, out_masks, out_colors, remapped_pen_accents, pad_px, ppm_eff
        )

        # Auto-attach 0.40 mm Joy Pen placement guides onto the highest structural sheet backing >= 80% of each appliqué layer.
        if multipiece_layers:
            for mp in multipiece_layers:
                li = int(mp.get("layer_idx", -1))
                if li < 1 or li >= len(out_masks):
                    continue
                mp_mask = out_masks[li] > 0
                mp_area = float(mp_mask.sum())
                if mp_area <= 0.0:
                    continue
                h_idx = -1
                for cand in range(li - 1, -1, -1):
                    if out_applique[cand]:
                        continue
                    if float((mp_mask & (out_masks[cand] > 0)).sum()) >= 0.80 * mp_area:
                        h_idx = cand
                        break
                if h_idx < 0:
                    continue
                r_guide_safe = max(2, int(round(1.0 * ppm_eff)))
                k_guide_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_guide_safe + 1, 2 * r_guide_safe + 1))
                safe_host = cv2.erode(out_masks[h_idx].astype(np.uint8), k_guide_safe) > 0
                # Inset placement guide 0.8 mm INSIDE the applique silhouette so it stays 100% hidden once glued!
                r_in = max(2, int(round(0.8 * ppm_eff)))
                k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))
                inset_mp = cv2.erode(mp_mask.astype(np.uint8), k_in) > 0
                clipped_mask = inset_mp & safe_host
                if not clipped_mask.any():
                    continue
                guides = extract_placement_guide_polylines(clipped_mask, ppm_eff, h_idx)
                if not guides:
                    continue
                mh, mw = out_masks[h_idx].shape[:2]
                for g in guides:
                    valid_polys: List[List[Tuple[float, float]]] = []
                    for poly in g.get("polylines_px") or []:
                        if len(poly) < 2:
                            continue
                        if not all(
                            0 <= int(round(px)) < mw and 0 <= int(round(py)) < mh and bool(safe_host[int(round(py)), int(round(px))])
                            for px, py in poly
                        ):
                            continue
                        pts_i32 = np.round(np.array(poly, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
                        chk_g = np.zeros((mh, mw), dtype=np.uint8)
                        cv2.polylines(chk_g, [pts_i32], False, 1, 1, cv2.LINE_8)
                        if not ((chk_g > 0) & (~safe_host)).any():
                            valid_polys.append([(float(px), float(py)) for px, py in poly])
                    if valid_polys:
                        pen_layers.append({
                            "host_layer_idx": int(h_idx),
                            "applique_layer_idx": int(li),
                            "is_placement_guide": True,
                            "color": _normalize_hex(g.get("color") or "#C0C0C0"),
                            "width_mm": 0.4,
                            "polylines_px": valid_polys,
                            "optional_accent": True,
                            "label": f"applique_{li}_placement_guide",
                        })

        # Also emit 0.40 mm Joy Pen occluded registration cues (inset >= 0.80 mm inside child landing footprint)
        # onto amodal_base / occluded_subpart parents so hidden registration ticks stay covered once adhered.
        if remapped_support_indices:
            existing_reg_pairs = {
                (int(pl.get("host_layer_idx", -1)), int(pl.get("applique_layer_idx", -1)))
                for pl in pen_layers
                if isinstance(pl, dict) and pl.get("is_placement_guide")
            }
            r_reg_safe = max(2, int(math.ceil(1.0 * ppm_eff)))
            k_reg_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_reg_safe + 1, 2 * r_reg_safe + 1))
            r_reg_in = max(2, int(math.ceil(0.85 * ppm_eff)))
            k_reg_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_reg_in + 1, 2 * r_reg_in + 1))
            for child_i, parent_i in sorted(remapped_support_indices.items()):
                if not (0 <= parent_i < child_i < len(out_masks)):
                    continue
                if (parent_i, child_i) in existing_reg_pairs:
                    continue
                p_meta = remapped_meta[parent_i] if parent_i < len(remapped_meta) else {}
                if not _meta_is_amodal_protected(p_meta):
                    continue
                landing_m = (out_masks[child_i] > 0) & (out_masks[parent_i] > 0) & (~t_ap_full)
                if not landing_m.any():
                    continue
                safe_p_host = cv2.erode(out_masks[parent_i].astype(np.uint8), k_reg_safe) > 0
                inset_child = cv2.erode(landing_m.astype(np.uint8), k_reg_in) > 0
                clipped_reg = inset_child & safe_p_host
                if not clipped_reg.any():
                    continue
                reg_guides = extract_placement_guide_polylines(clipped_reg, ppm_eff, parent_i)
                if not reg_guides:
                    continue
                mh, mw = out_masks[parent_i].shape[:2]
                for rg in reg_guides:
                    valid_reg_polys: List[List[Tuple[float, float]]] = []
                    for poly in rg.get("polylines_px") or []:
                        if len(poly) < 2:
                            continue
                        if not all(
                            0 <= int(round(px)) < mw
                            and 0 <= int(round(py)) < mh
                            and bool(safe_p_host[int(round(py)), int(round(px))])
                            and bool(inset_child[int(round(py)), int(round(px))])
                            for px, py in poly
                        ):
                            continue
                        pts_i32 = np.round(np.array(poly, dtype=np.float32)).astype(np.int32).reshape(-1, 1, 2)
                        chk_rg = np.zeros((mh, mw), dtype=np.uint8)
                        cv2.polylines(chk_rg, [pts_i32], False, 1, 1, cv2.LINE_8)
                        if not ((chk_rg > 0) & ((~safe_p_host) | (~inset_child))).any():
                            valid_reg_polys.append([(float(px), float(py)) for px, py in poly])
                    if valid_reg_polys:
                        pen_layers.append({
                            "host_layer_idx": int(parent_i),
                            "child_layer_idx": int(child_i),
                            "is_amodal_registration_cue": True,
                            "color": snap_to_joy_xtra_pen_hex(rg.get("color") or PLACEMENT_GUIDE_HEX)[1],
                            "width_mm": 0.4,
                            "stroke_width_pt": JOY_XTRA_FINE_PEN_WIDTH_PT,
                            "polylines_px": valid_reg_polys,
                            "optional_accent": True,
                            "label": f"amodal_{parent_i}_to_{child_i}_registration_cue",
                        })
    per_sheet_cc = [max(0, int(cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)[0] - 1)) for mk in out_masks]
    adj_des = [float(np.linalg.norm(_hex_to_lab(out_colors[i - 1]) - _hex_to_lab(out_colors[i]))) for i in range(1, len(out_colors))]

    return {
        "masks": out_masks,
        "colors": out_colors,
        "bondings": bondings,
        "ppm": ppm_eff,
        "pad_px": pad_px,
        "pen_layers": pen_layers,
        "pen_draw_paths": pen_layers,
        "multipiece_layers": multipiece_layers,
        "layer_metadata": remapped_meta,
        "support_layer_indices": remapped_support_indices,
        "amodal_protected_indices": amodal_protected_indices,
        "true_aperture_bboxes_px": out_true_aperture_bboxes,
        "true_aperture_mask": t_ap_full,
        "object_assemblies": remapped_assemblies,
        "adaptation_metrics": {
            "layer_count": len(out_masks),
            "max_components_per_sheet": max(per_sheet_cc) if per_sheet_cc else 0,
            "per_sheet_components": per_sheet_cc,
            "allow_multipiece_applique": bool(allow_multipiece_applique),
            "multipiece_sheet_count": len(multipiece_layers),
            "total_applique_pieces": sum(m["piece_count"] for m in multipiece_layers),
            "mean_snap_dE": round(mean_snap_de, 2),
            "pen_group_count": len(pen_layers),
            "pen_oob_vertices": int(pen_oob_vertices),
            "bridges_added": int(bridges_added),
            "islands_promoted": int(islands_promoted),
            "islands_dropped": int(islands_dropped),
            "min_adjacent_swatch_dE": round(min(adj_des) if adj_des else 0.0, 2),
            "plane_roles": [str(p.get("role", "")) for p in out_planes],
            "diecut_cumulative_aperture_stack": bool(diecut_cumulative_mode),
            "object_native_enabled": bool(amodal_res.get("enabled")),
            "amodal_protected_count": len(amodal_protected_indices),
            "true_aperture_count": len(out_true_aperture_bboxes),
            "peeler_meta": dict(peeler_used.get("peeler_meta") or {}),
        },
        "target_w_mm": wf,
        "target_h_mm": hf,
        "text_boxes": [],
        "peeler_result": peeler_used,
    }
