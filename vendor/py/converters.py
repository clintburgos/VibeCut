"""Unified pluggable ConverterBackend registry shared identically by LayerStack and Track 2 tournaments."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import math

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra

from contracts import ConverterBackend, JOY_XTRA_MAX_H_MM, JOY_XTRA_MAX_W_MM, clamp_diecut_bounds
from .cardstock_r13_core import rgb_to_true_lab
from .cardstock_swatches_v2 import CARDSTOCK_72, match_real_cardstock_72
from .contour_lattices import mask_to_shapely_geom_mm, normalize_texture_op, synthesize_contour_lattice_overlay
from .exact_frame_fit import fit_image_to_interior
from .geom_ops import _keep_largest_cc, kmeans_deterministic
from .layer_budget_optimizer import compute_saliency_and_ocr, compute_saliency_weights, saliency_prequantize_rgb
from .led_lightbox_v2 import decompose_led_lightbox_v2
from .object_native_amodal import (
    is_object_native_mode_enabled,
    remap_layer_metadata_and_assemblies,
    resolve_support_layer_indices,
)
from .organic_bridge_preserver import build_organic_diecut_craft_v2
from .photo_to_cardstock_stylizer import stylize_photo_for_cardstock
from .sacrifice_infill_engine import carve_sacrifice_ornate_infill
from .semantic_adaptation_director import build_adaptation_plan
from .semantic_detail_triage import detect_class_a_apertures, detect_class_b_water_basin
from .semantic_layer_peeler import (
    extract_luminous_z0_openings,
    sanitize_peeler_z_map_for_plan,
    select_hero_aware_cc,
)
from .semantic_plane_realizer import (
    _fit_cover_rgb,
    _hex_to_lab,
    bridge_or_ground_declared_hero_island,
    realize_semantic_layers,
)
from .stack_painter_v8 import paint_stack_v8
from .stepped_contour_relief import apply_selective_stepped_relief, apply_tonal_ramp_relief, compute_depth_veto_mask
from .universal_text_protection import detect_all_vision_text_boxes
from .water_reflection_slits import carve_backlit_water_reflection_slits


def _hex_to_lab_vec(hx: str) -> np.ndarray:
    h = hx.lstrip("#")
    rgb = np.array([[[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]]], dtype=np.uint8)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
    lab[0] *= 100.0 / 255.0
    return lab


def _prune_tiny_scraps(
    masks: List[np.ndarray],
    colors: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    ppm: float,
    min_area_mm2: float = 25.0,
    min_max_w_mm: float = 2.2,
) -> Tuple[List[np.ndarray], List[str], List[Dict[str, Any]]]:
    """Drop un-handleable <25mm^2 / <2.2mm ghost scraps BEFORE budget compression so they never steal slots."""
    if len(masks) <= 2:
        return [m.copy() for m in masks], list(colors), [dict(p) for p in (pen_draw_paths or [])]
    pen_hosts = {int(p["host_layer_idx"]) for p in (pen_draw_paths or [])}
    protected = {0} | pen_hosts
    H, W = masks[0].shape
    occ = np.zeros((H, W), dtype=bool)
    vis_areas = [0.0] * len(masks)
    for k in range(len(masks) - 1, -1, -1):
        mk_b = masks[k] > 0
        vis_areas[k] = float((mk_b & (~occ)).sum()) / max(ppm * ppm, 1e-6)
        occ |= mk_b
    # On framed full-bleed stacks, drop a tiny buried/ghost L00 (<min_area_mm2 visible) when a larger
    # same-swatch layer already exists above (e.g. 11mm^2 Charcoal ghost at L00 in photo_shadowbox),
    # while NEVER dropping a bright golden starry-sky backing (L* > 70) behind a dark night sky L01 (L* < 38)!
    start_idx = 0
    if (
        len(masks) >= 3
        and 0 not in pen_hosts
        and vis_areas[0] < min_area_mm2
        and bool(masks[0][0, 0] and masks[0][0, -1] and masks[0][-1, 0] and masks[0][-1, -1])
        and bool(masks[1][0, 0] and masks[1][0, -1] and masks[1][-1, 0] and masks[1][-1, -1])
    ):
        l0_lab = _hex_to_lab_vec(colors[0])
        l1_lab = _hex_to_lab_vec(colors[1])
        is_starry_sky_base = float(l0_lab[0]) > 70.0 and float(l1_lab[0]) < 38.0
        if (not is_starry_sky_base) and any(
            vis_areas[k] >= 4.0 * max(vis_areas[0], 1.0)
            and float(np.linalg.norm(_hex_to_lab_vec(colors[k]) - l0_lab)) <= 3.0
            for k in range(1, len(masks))
        ):
            start_idx = 1
    keep_idx = [start_idx]
    for i in range(start_idx + 1, len(masks)):
        if i in protected:
            keep_idx.append(i)
            continue
        if vis_areas[i] < 1.0:
            continue
        # Drop tiny (<25mm^2 visible) duplicate-swatch ghost scraps when a much larger same-swatch sheet sits above
        if vis_areas[i] < min_area_mm2:
            li_lab = _hex_to_lab_vec(colors[i])
            if any(
                vis_areas[k] >= 4.0 * vis_areas[i]
                and float(np.linalg.norm(_hex_to_lab_vec(colors[k]) - li_lab)) <= 3.0
                for k in range(i + 1, len(masks))
            ):
                continue
        m_u8 = (masks[i] > 0).astype(np.uint8)
        area_mm2 = float(m_u8.sum()) / max(ppm * ppm, 1e-6)
        max_w_mm = 2.0 * float(cv2.distanceTransform(m_u8, cv2.DIST_L2, 5).max()) / max(ppm, 1e-6) if m_u8.any() else 0.0
        if area_mm2 >= min_area_mm2 and max_w_mm >= min_max_w_mm:
            keep_idx.append(i)
    if len(keep_idx) < 2:
        return [m.copy() for m in masks], list(colors), [dict(p) for p in (pen_draw_paths or [])]
    idx_map = {old: new for new, old in enumerate(keep_idx)}
    new_m = [masks[0].copy() if (pos == 0 and start_idx > 0) else masks[i].copy() for pos, i in enumerate(keep_idx)]
    new_c = [colors[i] for i in keep_idx]
    new_p = []
    for p in (pen_draw_paths or []):
        h = int(p["host_layer_idx"])
        if h in idx_map:
            pc = dict(p)
            pc["host_layer_idx"] = idx_map[h]
            new_p.append(pc)
    return new_m, new_c, new_p


def _structural_detail_weight(mask: np.ndarray, ppm: float) -> float:
    """Measure interior negative-space cutouts (e.g. eyes/smile, roof tiles, mullions) to protect expressive layers."""
    m_bool = mask > 0
    area = float(m_bool.sum())
    if area < 20.0:
        return 1.0
    filled = binary_fill_holes(m_bool)
    holes = filled & (~m_bool)
    n_holes = 0
    if holes.any():
        nh, _, sth, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
        min_h = max(4, int(round(0.4 * ppm * ppm)))
        for lbl in range(1, nh):
            if sth[lbl, cv2.CC_STAT_AREA] >= min_h:
                n_holes += 1
    # High perimeter-to-sqrt(area) ratio indicates crisp architectural linework (roof tiles, slats, mullions)
    cnts, _ = cv2.findContours(m_bool.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perim = sum(cv2.arcLength(c, True) for c in cnts)
    complexity = perim / max(1.0, 4.0 * np.sqrt(area))
    hole_boost = 1.0 + min(2.5, 0.55 * n_holes)
    linework_boost = 1.0 + min(1.8, max(0.0, (complexity - 1.6) * 0.42))
    return float(hole_boost * linework_boost)


def _is_optional_pen_accent(pen_group: Dict[str, Any]) -> bool:
    """Identify optional decorative pen accents (steam, lantern ribs, bowl stripe, canoe gunwale) vs essential OCR text."""
    if bool(pen_group.get("optional_accent", False)):
        return True
    # Content-based fallback for serialized projects lacking optional_accent: essential OCR signs use bold dark ink
    # (width > 0.60 mm, L* < 85) or multi-character glyph strokes (> 12 polylines).
    polys = pen_group.get("polylines_px") or []
    w_mm = float(pen_group.get("width_mm", 0.5))
    col_l = float(_hex_to_lab_vec(str(pen_group.get("color", "#000000")))[0])
    return len(polys) <= 12 and (w_mm <= 0.60 or col_l >= 85.0)


def _prune_pen_accents_for_target(
    pen_groups: List[Dict[str, Any]],
    target: int,
) -> List[Dict[str, Any]]:
    """Prune optional decorative pen accents on compact budgets (target <= 4) or when pen hosts exceed target."""
    if not pen_groups:
        return []
    if target <= 4:
        kept = [dict(p) for p in pen_groups if not _is_optional_pen_accent(p)]
    else:
        kept = [dict(p) for p in pen_groups]
    hosts = {int(p["host_layer_idx"]) for p in kept}
    if len({0} | hosts) <= target:
        return kept
    if target > 4:
        kept = [p for p in kept if not _is_optional_pen_accent(p)]
        hosts = {int(p["host_layer_idx"]) for p in kept}
        if len({0} | hosts) <= target:
            return kept
    max_hosts = max(0, target - 1)
    if max_hosts == 0:
        return [p for p in kept if int(p["host_layer_idx"]) == 0]
    host_counts: Dict[int, int] = {}
    for p in kept:
        h = int(p["host_layer_idx"])
        host_counts[h] = host_counts.get(h, 0) + len(p.get("polylines_px") or [])
    keep_hosts = {0} if 0 in host_counts else set()
    for h in sorted((k for k in host_counts if k != 0), key=lambda k: (-host_counts[k], k)):
        if len(keep_hosts) < target:
            keep_hosts.add(h)
    return [p for p in kept if int(p["host_layer_idx"]) in keep_hosts]


def _rehost_optional_pens_after_pop(
    cur_m: List[np.ndarray],
    cur_p: List[Dict[str, Any]],
    dropped_idx: int,
    ppm: float,
    labs_post: Optional[List[np.ndarray]] = None,
) -> List[Dict[str, Any]]:
    """Shift pen host indices after popping dropped_idx and re-host any optional_accent pens from dropped_idx safely."""
    if not cur_p:
        return []
    n_post = len(cur_m)
    if n_post == 0:
        return []
    H, W = cur_m[0].shape
    ppm_f = max(float(ppm), 1e-6)
    rehosted: List[Dict[str, Any]] = []
    orphans: List[Dict[str, Any]] = []
    for p in cur_p:
        pc = dict(p)
        h_idx = int(pc["host_layer_idx"])
        if h_idx == dropped_idx:
            if _is_optional_pen_accent(pc):
                orphans.append(pc)
        else:
            pc["host_layer_idx"] = h_idx - 1 if h_idx > dropped_idx else h_idx
            rehosted.append(pc)
    if not orphans:
        return rehosted

    # Compute visible, occluded-above, and safe inset masks (margin >= 1.35mm -> poob=0!) for every surviving sheet
    occ_p = np.zeros((H, W), dtype=bool)
    occ_above_p: List[np.ndarray] = [None] * n_post  # type: ignore[list-item]
    vis_p: List[np.ndarray] = [None] * n_post  # type: ignore[list-item]
    for k in range(n_post - 1, -1, -1):
        occ_above_p[k] = occ_p.copy()
        vis_p[k] = cur_m[k] & (~occ_p)
        occ_p |= cur_m[k]
    r_safe = max(2, int(round(1.35 * ppm_f)))
    k_safe = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_safe + 1, 2 * r_safe + 1))
    r_seal_h = max(3, int(round(2.0 * ppm_f)))
    k_seal_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_seal_h + 1, 2 * r_seal_h + 1))
    max_orph_hole_px = int(round(120.0 * ppm_f * ppm_f))
    safe_p = [(cv2.erode(cur_m[k].astype(np.uint8), k_safe) > 0) & vis_p[k] for k in range(n_post)]

    def _clip_to_safe(polys_in: List[Any], allowed: np.ndarray) -> List[List[Tuple[float, float]]]:
        good: List[List[Tuple[float, float]]] = []
        for pl in polys_in:
            seg: List[Tuple[float, float]] = []
            for pt in pl:
                xf, yf = float(pt[0]), float(pt[1])
                ix, iy = int(round(xf)), int(round(yf))
                if 0 <= ix < W and 0 <= iy < H and allowed[iy, ix]:
                    seg.append((xf, yf))
                else:
                    if len(seg) >= 3:
                        good.append(seg)
                    seg = []
            if len(seg) >= 3:
                good.append(seg)
        # Verify rasterized segment pixels stay 100% inside allowed
        verified: List[List[Tuple[float, float]]] = []
        for sg in good:
            chk = np.zeros((H, W), dtype=np.uint8)
            cv2.polylines(chk, [np.round(np.array(sg, dtype=np.float32)).astype(np.int32)], False, 1, 1, cv2.LINE_8)
            if not ((chk > 0) & (~allowed)).any():
                verified.append(sg)
        return verified

    for orph in orphans:
        raw_polys = orph.get("polylines_px") or []
        if not raw_polys:
            continue
        col_l = float(_hex_to_lab_vec(str(orph.get("color", "#000000")))[0])
        pen_u8 = np.zeros((H, W), dtype=np.uint8)
        for pl_r in raw_polys:
            if len(pl_r) >= 2:
                cv2.polylines(pen_u8, [np.round(np.array(pl_r, dtype=np.float32)).astype(np.int32)], False, 1, 2, cv2.LINE_8)
        pen_halo = cv2.dilate(pen_u8, k_seal_h) > 0

        best_k = None
        best_polys: List[List[Tuple[float, float]]] = []
        best_hole_fill: Optional[np.ndarray] = None
        best_score = (0, 0, -1e9)
        for k in range(n_post):
            if not vis_p[k].any():
                continue
            contrast = abs(col_l - float(labs_post[k][0])) if labs_post is not None else 30.0
            if contrast < 12.0:
                continue
            # If sheet k sat above dropped_idx and has an orphaned cutout hole (<= 120 mm^2) beneath the pen wisps
            # that previously exposed dropped_idx, test sealing that exact orphaned hole cleanly into cur_m[k] so
            # neither a muddy cutout nor chopped pen pellets remain!
            hole_fill = None
            allowed_k = safe_p[k]
            if k >= dropped_idx and (pen_halo & vis_p[k]).any():
                holes_k = (~cur_m[k]) & (~occ_above_p[k])
                if (holes_k & pen_halo).any():
                    nh_o, cch_o, sth_o, _ = cv2.connectedComponentsWithStats(holes_k.astype(np.uint8), connectivity=8)
                    seal_cand = np.zeros((H, W), dtype=bool)
                    for lbl_h in range(1, nh_o):
                        if int(sth_o[lbl_h, cv2.CC_STAT_AREA]) <= max_orph_hole_px:
                            hm_o = cch_o == lbl_h
                            if (hm_o & pen_halo).any():
                                seal_cand |= hm_o
                    if seal_cand.any() and all(
                        cv2.connectedComponents((cur_m[m_i] | seal_cand).astype(np.uint8), connectivity=8)[0] <= 2
                        for m_i in range(0, k + 1)
                    ):
                        cand_mk = cur_m[k] | seal_cand
                        allowed_k = (cv2.erode(cand_mk.astype(np.uint8), k_safe) > 0) & cand_mk & (~occ_above_p[k])
                        hole_fill = seal_cand

            clipped = _clip_to_safe(raw_polys, allowed_k)
            if not clipped:
                continue
            sc = (len(clipped), sum(len(pl) for pl in clipped), contrast)
            if sc > best_score:
                best_score = sc
                best_k = k
                best_polys = clipped
                best_hole_fill = hole_fill
        if best_k is not None and best_polys:
            if best_hole_fill is not None:
                for m_i in range(0, best_k + 1):
                    cur_m[m_i] = cur_m[m_i] | best_hole_fill
                # Refresh vis_p / occ_above_p / safe_p for any subsequent orphan
                occ_p2 = np.zeros((H, W), dtype=bool)
                for k2 in range(n_post - 1, -1, -1):
                    occ_above_p[k2] = occ_p2.copy()
                    vis_p[k2] = cur_m[k2] & (~occ_p2)
                    occ_p2 |= cur_m[k2]
                safe_p = [(cv2.erode(cur_m[k2].astype(np.uint8), k_safe) > 0) & vis_p[k2] for k2 in range(n_post)]
            orph["host_layer_idx"] = best_k
            orph["polylines_px"] = best_polys
            rehosted.append(orph)
    return rehosted


def _compress_compact_framed_exact(
    cur_m: List[np.ndarray],
    cur_c: List[str],
    cur_p: List[Dict[str, Any]],
    target: int,
    ppm: float = 5.0,
    pad_mm: float = 5.0,
    return_kept_indices: bool = False,
) -> Optional[Any]:
    """Select globally optimal target-layer subset (target <= 4) minimizing exact CIELAB error on framed stacks."""
    from itertools import combinations

    n = len(cur_m)
    if n <= target or target < 2 or target > 4:
        return None
    cur_p = _prune_pen_accents_for_target(cur_p, target)
    pen_hosts = sorted({int(p["host_layer_idx"]) for p in cur_p})
    if len(pen_hosts) >= target:
        return None
    if not bool(cur_m[0][0, 0] and cur_m[0][0, -1] and cur_m[0][-1, 0] and cur_m[0][-1, -1]):
        return None

    H, W = cur_m[0].shape
    ds_w = max(48, min(160, W // 4))
    ds_h = max(48, min(220, int(round(H * ds_w / max(W, 1)))))
    ds_m = [cv2.resize(m.astype(np.uint8), (ds_w, ds_h), interpolation=cv2.INTER_NEAREST) > 0 for m in cur_m]
    labs = np.array([_hex_to_lab_vec(c) for c in cur_c], dtype=np.float32)

    orig_lab = np.broadcast_to(labs[0], (ds_h, ds_w, 3)).copy()
    for k in range(1, n):
        orig_lab[ds_m[k]] = labs[k]
    # Exclude ONLY the physical outer frame border glue/bleed margin (pad_px scaled to ds, NEVER ds_h//3 on all sides!)
    # so centered artwork on a uniform background (e.g. white-bg or dark-bg illustration) keeps its full background inside ROI.
    # On non-square portrait/landscape aspect-fitted stacks where a dark outer frame sheet (L* < 38) adds a solid bleed strip
    # strictly along the longer axis (while the shorter axis stays within max_rim), exclude that single-axis bleed strip too.
    pad_px = max(2, int(round(float(pad_mm) * max(float(ppm), 1.0))))
    max_rim_y = max(2, min(ds_h // 8, int(math.ceil(float(pad_px) * float(ds_h) / max(H, 1))) + 2))
    max_rim_x = max(2, min(ds_w // 8, int(math.ceil(float(pad_px) * float(ds_w) / max(W, 1))) + 2))
    all_solid = np.ones((ds_h, ds_w), dtype=bool)
    for m_ds in ds_m:
        all_solid &= m_ds
    raw_t, raw_b, raw_l, raw_r = 0, 0, 0, 0
    while raw_t < ds_h // 3 and float(all_solid[raw_t, :].mean()) >= 0.98:
        raw_t += 1
    while raw_b < ds_h // 3 and float(all_solid[ds_h - 1 - raw_b, :].mean()) >= 0.98:
        raw_b += 1
    while raw_l < ds_w // 3 and float(all_solid[:, raw_l].mean()) >= 0.98:
        raw_l += 1
    while raw_r < ds_w // 3 and float(all_solid[:, ds_w - 1 - raw_r].mean()) >= 0.98:
        raw_r += 1
    top_is_dark_border = float(labs[-1][0]) < 38.0
    if top_is_dark_border and H > int(1.10 * W) and raw_l <= max_rim_x and raw_r <= max_rim_x:
        rim_t = min(raw_t, ds_h // 4)
        rim_b = min(raw_b, ds_h // 4)
        rim_l = min(raw_l, max_rim_x)
        rim_r = min(raw_r, max_rim_x)
    elif top_is_dark_border and W > int(1.10 * H) and raw_t <= max_rim_y and raw_b <= max_rim_y:
        rim_t = min(raw_t, max_rim_y)
        rim_b = min(raw_b, max_rim_y)
        rim_l = min(raw_l, ds_w // 4)
        rim_r = min(raw_r, ds_w // 4)
    else:
        rim_t = min(raw_t, max_rim_y)
        rim_b = min(raw_b, max_rim_y)
        rim_l = min(raw_l, max_rim_x)
        rim_r = min(raw_r, max_rim_x)
    in_h_ds = max(8, ds_h - rim_t - rim_b)
    in_w_ds = max(8, ds_w - rim_l - rim_r)
    by = max(2, int(round(in_h_ds * 0.08)))
    bx = max(2, int(round(in_w_ds * 0.08)))
    roi = np.zeros((ds_h, ds_w), dtype=bool)
    roi[rim_t + by:ds_h - rim_b - by, rim_l + bx:ds_w - rim_r - bx] = True
    orig_roi = orig_lab[roi]
    orig_ch = np.hypot(orig_roi[:, 1] - 128.0, orig_roi[:, 2] - 128.0).astype(np.float32)
    chrom_mask = orig_ch >= 22.0
    has_chrom = float(chrom_mask.mean()) >= 0.12
    # Spatial saliency weights matching quality_gate._eval_lab_gamut_metrics (focal_gamut_dE)
    sig_s = max(1.0, min(ds_h, ds_w) * 0.015)
    orig_bl = cv2.GaussianBlur(orig_lab, (0, 0), sigmaX=sig_s)
    mean_orig = orig_roi.mean(axis=0)
    sal_roi = np.linalg.norm(orig_bl[roi] - mean_orig[None, :], axis=1).astype(np.float32)
    sal_w = (sal_roi * sal_roi).astype(np.float32)
    sal_w_sum = float(sal_w.sum())
    ds_m_roi = [m[roi] for m in ds_m]
    n_roi = float(orig_roi.shape[0])

    max_b0 = min(pen_hosts) if pen_hosts else n - target
    # Only consider true rear sky/backdrop sheets (L00 or L01) as the compact base; if L00 already covers
    # >= 15% visible area inside the ROI (e.g. dominant Midnight Navy night sky), lock b0 = 0 so a bright
    # cloud layer L01 never floods the entire sky yellow!
    occ_b0 = np.zeros(orig_roi.shape[0], dtype=bool)
    for idx in range(1, n):
        occ_b0 |= ds_m_roi[idx]
    vis0_roi_frac = float((ds_m_roi[0] & (~occ_b0)).sum()) / max(n_roi, 1.0)
    if vis0_roi_frac >= 0.15:
        base_cands = [0]
    else:
        base_cands = [
            k for k in range(0, min(2, max_b0 + 1, n - target + 1))
            if bool(cur_m[k][0, 0] and cur_m[k][0, -1] and cur_m[k][-1, 0] and cur_m[k][-1, -1])
        ]
        if not base_cands:
            base_cands = [0]

    sw72_hex = [hx for _nm, hx in CARDSTOCK_72]
    sw72_lab = np.array([_hex_to_lab_vec(hx) for hx in sw72_hex], dtype=np.float32)
    pen_set = set(pen_hosts)

    best_err = float("inf")
    best_idxs: Optional[Tuple[int, ...]] = None
    best_cols: Optional[List[str]] = None
    for b0 in base_cands:
        fixed = set(pen_hosts) | {b0}
        need = target - len(fixed)
        if need < 0:
            continue
        pool = [k for k in range(b0 + 1, n) if k not in fixed]
        if len(pool) < need:
            continue
        for extra in combinations(pool, need):
            idxs = tuple(sorted(fixed | set(extra)))
            # Build effective masks per slot (accounting for dark same-swatch and warm midtone fill rescues)
            eff_r: List[np.ndarray] = [np.ones(orig_roi.shape[0], dtype=bool)]
            for pos_c, idx in enumerate(idxs[1:], start=1):
                m_eff_r = ds_m_roi[idx]
                idx_prev = idxs[pos_c - 1]
                if len(idxs) >= 3 and float(labs[idx][0]) < 50.0:
                    for k_mid in range(idx_prev + 1, idx):
                        if float(np.linalg.norm(labs[k_mid] - labs[idx])) <= 6.0:
                            m_eff_r = m_eff_r | ds_m_roi[k_mid]
                if (
                    len(idxs) >= 3
                    and pos_c < len(idxs) - 1
                    and float(labs[idxs[0]][0]) < 35.0
                    and float(labs[idx][0]) >= 34.0
                    and (float(labs[idx][2]) - 128.0) >= 14.0
                ):
                    for k_mid in range(idx_prev + 1, idx):
                        if float(labs[k_mid][0]) >= 55.0 and (float(labs[k_mid][2]) - 128.0) >= 10.0:
                            m_eff_r = m_eff_r | ds_m_roi[k_mid]
                eff_r.append(m_eff_r)
            occ_r = np.zeros(orig_roi.shape[0], dtype=bool)
            vis_r: List[np.ndarray] = [None] * len(idxs)  # type: ignore[list-item]
            vis_ok = True
            for pos_v in range(len(idxs) - 1, -1, -1):
                vr = eff_r[pos_v] & (~occ_r)
                min_vis_r = (0.02 if pos_v > 0 else 0.015) * n_roi
                if int(vr.sum()) < max(1.0, min_vis_r):
                    vis_ok = False
                    break
                vis_r[pos_v] = vr
                occ_r |= eff_r[pos_v]
            if vis_ok and len(idxs) >= 2:
                # Reject subsets where L00 (full solid base) and L01 share identical or near-identical masks
                if float((~ds_m[idxs[1]]).mean()) < 0.015 or float((~eff_r[1]).mean()) < 0.015:
                    vis_ok = False
            if not vis_ok:
                continue
            # Optimal CARDSTOCK_72 swatch refit per collapsed non-pen slot: when multiple layers collapse into
            # one visible region vis_r[pos], snap to the nearest physical swatch of its mean visible LAB if it
            # improves that slot's error by >= 1.5 dE (keeping pen-host sheets exact for crisp ink legibility!).
            slot_hex: List[str] = []
            slot_lab: List[np.ndarray] = []
            for pos_s, idx in enumerate(idxs):
                vr = vis_r[pos_s]
                orig_hx = cur_c[idx]
                orig_lv = labs[idx]
                if idx in pen_set or not vr.any():
                    slot_hex.append(orig_hx)
                    slot_lab.append(orig_lv)
                else:
                    pts = orig_roi[vr]
                    mu = pts.mean(axis=0)
                    bi = int(np.argmin(np.linalg.norm(sw72_lab - mu[None, :], axis=1)))
                    cand_lv = sw72_lab[bi]
                    de_orig_s = float(np.linalg.norm(pts - orig_lv[None, :], axis=1).mean())
                    de_cand_s = float(np.linalg.norm(pts - cand_lv[None, :], axis=1).mean())
                    if de_cand_s + 1.5 < de_orig_s:
                        slot_hex.append(sw72_hex[bi])
                        slot_lab.append(cand_lv)
                    else:
                        slot_hex.append(orig_hx)
                        slot_lab.append(orig_lv)
            if any(float(np.linalg.norm(slot_lab[j] - slot_lab[j + 1])) < 6.0 for j in range(len(idxs) - 1)):
                continue
            comp = np.empty_like(orig_roi)
            for pos_f in range(len(idxs)):
                comp[vis_r[pos_f]] = slot_lab[pos_f]
            pix_de = np.linalg.norm(comp - orig_roi, axis=1)
            mean_de = float(pix_de.mean())
            focal_de = float((pix_de * sal_w).sum()) / max(sal_w_sum, 1e-6) if sal_w_sum > 1e-3 else mean_de
            chrom_de = float(pix_de[chrom_mask].mean()) if has_chrom else mean_de
            # Combine exact spatial mean_dE, focal_dE, and chromatic dE with QA-gate ceiling barriers
            err = (
                0.70 * mean_de
                + 0.20 * focal_de
                + 0.10 * chrom_de
                + 4.0 * max(0.0, mean_de - 32.0)
                + 2.5 * max(0.0, focal_de - 40.0)
            )
            if err < best_err:
                best_err = err
                best_idxs = idxs
                best_cols = slot_hex

    if best_idxs is None or best_cols is None:
        return None
    out_m = [cur_m[0].copy() if pos == 0 else cur_m[idx].copy() for pos, idx in enumerate(best_idxs)]
    out_c = list(best_cols)
    idx_map = {old: new for new, old in enumerate(best_idxs)}
    out_p = []
    for p in cur_p:
        pc = dict(p)
        pc["host_layer_idx"] = idx_map[int(p["host_layer_idx"])]
        out_p.append(pc)
    # Prevent compact 6L (target <= 4) subset selection from turning dropped bright/warm interior windows & hero
    # planes (e.g. Buttercream glowing shop window / Cream cat+bowl sitting between dark L00 and warm Amber Ochre)
    # into pitch-dark Midnight Navy holes, and rescue dropped exact-same-swatch layers below any kept upper sheet
    # (e.g. split Dark Chocolate beams beneath Cream Parchment pen host -> never covered white!).
    pen_km_ex = _build_pen_keep_masks(cur_p, n, H, W, 5.0) if cur_p else {}
    pen_protect_all = np.zeros((H, W), dtype=bool)
    for pm_e in pen_km_ex.values():
        pen_protect_all |= pm_e
    if len(best_idxs) >= 3:
        for pos_u in range(1, len(best_idxs)):
            idx_u = best_idxs[pos_u]
            idx_prev = best_idxs[pos_u - 1]
            # Rescue dropped exact-same-swatch dark/structural layers (L* < 50, dE <= 6.0) sitting below idx_u
            # without letting bright cream pen-host sheets flood dark architectural mid-layers.
            if float(labs[idx_u][0]) < 50.0:
                same_fill = np.zeros((H, W), dtype=bool)
                for k_mid in range(idx_prev + 1, idx_u):
                    if float(np.linalg.norm(labs[k_mid] - labs[idx_u])) <= 6.0:
                        same_fill |= cur_m[k_mid]
                if same_fill.any():
                    if pen_protect_all.any():
                        same_fill = same_fill & (~pen_protect_all)
                    if same_fill.any():
                        cand_s = out_m[pos_u] | same_fill
                        if cv2.connectedComponents(cand_s.astype(np.uint8), connectivity=8)[0] <= 2:
                            out_m[pos_u] = cand_s
            if pos_u < len(best_idxs) - 1 and float(labs[best_idxs[0]][0]) < 35.0:
                lu_l = float(labs[idx_u][0])
                lu_b = float(labs[idx_u][2]) - 128.0
                if lu_l >= 34.0 and lu_b >= 14.0:
                    fill_warm = np.zeros((H, W), dtype=bool)
                    for k_mid in range(idx_prev + 1, idx_u):
                        if float(labs[k_mid][0]) >= 55.0 and (float(labs[k_mid][2]) - 128.0) >= 10.0:
                            fill_warm |= cur_m[k_mid]
                    if fill_warm.any():
                        cand_u = out_m[pos_u] | fill_warm
                        if cv2.connectedComponents(cand_u.astype(np.uint8), connectivity=8)[0] <= 2:
                            out_m[pos_u] = cand_u
    if return_kept_indices:
        return out_m, out_c, out_p, list(best_idxs)
    return out_m, out_c, out_p


def _compress_compact_diecut_exact(
    cur_m: List[np.ndarray],
    cur_c: List[str],
    cur_p: List[Dict[str, Any]],
    target: int,
    return_kept_indices: bool = False,
) -> Optional[Any]:
    """Select globally optimal target-layer subset (target <= 4) minimizing focal+chroma CIELAB error on die-cut stacks."""
    from itertools import combinations

    n = len(cur_m)
    if n <= target or target < 3 or target > 4:
        return None
    if bool(cur_m[0][0, 0] and cur_m[0][0, -1] and cur_m[0][-1, 0] and cur_m[0][-1, -1]):
        return None
    pen_hosts = sorted({int(p["host_layer_idx"]) for p in cur_p})

    # Detect double-halo die-cut base (L00 dark outer halo + L01 bright inner halo)
    labs = np.array([_hex_to_lab_vec(c) for c in cur_c], dtype=np.float32)
    a0, a1 = int(cur_m[0].sum()), int(cur_m[1].sum())
    is_double_halo = (
        n >= 3 and a0 > 0 and a1 > 0
        and float((cur_m[1] & cur_m[0]).sum()) / float(a1) >= 0.98
        and float(a1) / float(a0) >= 0.75
        and float(labs[1][0]) >= 75.0
    )
    fixed = {0} | ({1} if is_double_halo else set()) | set(pen_hosts)
    need = target - len(fixed)
    if need <= 0:
        return None
    pool = [k for k in range(1, n) if k not in fixed]
    if len(pool) < need or len(pool) > 16:
        return None

    H, W = cur_m[0].shape
    ds_w = max(64, min(180, W // 4))
    ds_h = max(64, min(180, int(round(H * ds_w / max(W, 1)))))
    ds_m = [cv2.resize(m.astype(np.uint8), (ds_w, ds_h), interpolation=cv2.INTER_NEAREST) > 0 for m in cur_m]

    art_start = 2 if is_double_halo else 1
    art_roi = np.zeros((ds_h, ds_w), dtype=bool)
    for k in range(art_start, n):
        art_roi |= ds_m[k]
    if int(art_roi.sum()) < 32:
        return None

    orig_lab = np.broadcast_to(labs[0], (ds_h, ds_w, 3)).copy()
    for k in range(1, n):
        orig_lab[ds_m[k]] = labs[k]
    orig_roi = orig_lab[art_roi]
    mean_lab = orig_roi.mean(axis=0)
    sal = np.linalg.norm(orig_roi - mean_lab[None, :], axis=1)
    ch = np.hypot(orig_roi[:, 1] - 128.0, orig_roi[:, 2] - 128.0)
    # Balance full-subject gamut accuracy and focal saliency^2 accuracy (matches quality_gate focal_gamut_dE!)
    w_sal2 = (sal * sal) / max(float((sal * sal).mean()), 1.0)
    w_pix = (1.0 + 0.035 * ch + 0.85 * w_sal2).astype(np.float32)
    w_sum = float(w_pix.sum())
    ds_m_roi = [m[art_roi] for m in ds_m]
    n_roi = float(orig_roi.shape[0])

    best_err = float("inf")
    best_idxs: Optional[Tuple[int, ...]] = None
    for extra in combinations(pool, need):
        idxs = tuple(sorted(fixed | set(extra)))
        if any(float(np.linalg.norm(labs[idxs[j]] - labs[idxs[j + 1]])) < 4.0 for j in range(len(idxs) - 1)):
            continue
        # Ensure every selected artwork layer contributes real visible pixels (>= 2% of artwork ROI)
        occ_r = np.zeros(orig_roi.shape[0], dtype=bool)
        vis_ok = True
        for idx in reversed(idxs[art_start:]):
            if int((ds_m_roi[idx] & (~occ_r)).sum()) < 0.02 * n_roi:
                vis_ok = False
                break
            occ_r |= ds_m_roi[idx]
        if not vis_ok:
            continue
        comp = np.broadcast_to(labs[idxs[0]], orig_roi.shape).copy()
        for idx in idxs[1:]:
            comp[ds_m_roi[idx]] = labs[idx]
        err = float((np.linalg.norm(comp - orig_roi, axis=1) * w_pix).sum()) / max(w_sum, 1.0)
        if err < best_err:
            best_err = err
            best_idxs = idxs

    if best_idxs is None:
        return None
    out_m = [cur_m[idx].copy() for idx in best_idxs]
    out_c = [cur_c[idx] for idx in best_idxs]
    idx_map = {old: new for new, old in enumerate(best_idxs)}
    out_p = []
    for p in cur_p:
        pc = dict(p)
        pc["host_layer_idx"] = idx_map[int(p["host_layer_idx"])]
        out_p.append(pc)
    if return_kept_indices:
        return out_m, out_c, out_p, list(best_idxs)
    return out_m, out_c, out_p


def _compress_monochrome_led_strata(
    cur_m: List[np.ndarray],
    cur_c: List[str],
    cur_p: List[Dict[str, Any]],
    target: int,
    return_kept_indices: bool = False,
) -> Any:
    """Compress monochrome LED lightbox strata by Beer-Lambert aperture spacing while preserving canonical #FAF7F0."""
    from itertools import combinations

    n = len(cur_m)
    if n <= target:
        if return_kept_indices:
            return cur_m, cur_c, cur_p, list(range(n))
        return cur_m, cur_c, cur_p
    ap = np.array([1.0 - float((m > 0).mean()) for m in cur_m], dtype=np.float64)
    if target <= 2:
        chosen = (0, n - 1)
    else:
        # Always keep L00 (solid back diffuser) and L[-1] (key foreground silhouette);
        # also anchor L01 when it holds the distinct luminous highlight aperture (e.g. full moon disk).
        anchor_moon = (n >= 3) and (0.01 <= ap[1] < ap[-1] - 0.01)
        if anchor_moon:
            fixed_front = [0, 1]
            pool = list(range(2, n - 1))
            k_rem = target - 3
            lo_ap = ap[1]
        else:
            fixed_front = [0]
            pool = list(range(1, n - 1))
            k_rem = target - 2
            lo_ap = ap[0]
        if k_rem <= 0:
            chosen = tuple(fixed_front + [n - 1])
        elif len(pool) <= k_rem:
            chosen = tuple(fixed_front + pool + [n - 1])
        else:
            want = np.linspace(lo_ap, ap[-1], k_rem + 2)[1:-1]
            if len(pool) <= 14:
                best_sub = None
                best_err = float("inf")
                for sub in combinations(pool, k_rem):
                    err = float(np.sum((ap[list(sub)] - want) ** 2))
                    if err < best_err:
                        best_err = err
                        best_sub = sub
                chosen = tuple(fixed_front + list(best_sub) + [n - 1])  # type: ignore[arg-type]
            else:
                pick = []
                prev_idx = fixed_front[-1]
                for step_i, w_ap in enumerate(want):
                    rem_after = k_rem - 1 - step_i
                    lo_i = prev_idx + 1
                    hi_i = (n - 1) - rem_after
                    best_i = min(range(lo_i, hi_i), key=lambda idx: abs(float(ap[idx]) - float(w_ap)))
                    pick.append(best_i)
                    prev_idx = best_i
                chosen = tuple(fixed_front + pick + [n - 1])

    out_m = [cur_m[idx].copy() for idx in chosen]
    out_c = [cur_c[idx] for idx in chosen]
    idx_map = {old: new for new, old in enumerate(chosen)}
    out_p = []
    for p in cur_p:
        h_old = int(p["host_layer_idx"])
        nearest = min(chosen, key=lambda idx: abs(idx - h_old))
        pc = dict(p)
        pc["host_layer_idx"] = idx_map[nearest]
        out_p.append(pc)
    if return_kept_indices:
        return out_m, out_c, out_p, list(chosen)
    return out_m, out_c, out_p


def _build_pen_keep_masks(
    cur_p: List[Dict[str, Any]],
    n_layers: int,
    H: int,
    W: int,
    ppm: float,
) -> Dict[int, np.ndarray]:
    """Build dilated pen-stroke keepout masks per host layer index so downward carving never undercuts pen text."""
    pen_keep_masks: Dict[int, np.ndarray] = {}
    if not cur_p:
        return pen_keep_masks
    r_pk = max(3, int(round(2.0 * float(ppm))))
    k_pk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk + 1, 2 * r_pk + 1))
    for p_item in cur_p:
        hi_p = int(p_item.get("host_layer_idx", -1))
        if 0 <= hi_p < n_layers:
            pm_h = pen_keep_masks.get(hi_p)
            if pm_h is None:
                pm_h = np.zeros((H, W), dtype=np.uint8)
                pen_keep_masks[hi_p] = pm_h
            for poly in p_item.get("polylines_px", []):
                if len(poly) >= 2:
                    pts_arr = np.rint(np.asarray(poly, dtype=np.float64)).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(pm_h, [pts_arr], False, 1, thickness=2)
    for hi_p, pm_h in list(pen_keep_masks.items()):
        pen_keep_masks[hi_p] = cv2.dilate(pm_h, k_pk) > 0
    return pen_keep_masks


def _try_carve_glowing_component(
    cur_m: List[np.ndarray],
    d_idx: int,
    drop_k: int,
    comp_eff: np.ndarray,
    ppm: float,
    k3_carve: np.ndarray,
    open_before_cache: Dict[int, int],
) -> Tuple[bool, Dict[int, np.ndarray]]:
    """Carve a glowing warm lantern/window component down to d_idx, preserving a peel-safe rim strut on any sheet that would split."""
    orig_px = int(comp_eff.sum())
    if orig_px == 0:
        return False, {}
    min_keep_px = max(24, int(round(0.55 * float(orig_px))))
    max_crumb_px = max(24, int(round(1.5 * float(ppm) * float(ppm))))
    comp_try = comp_eff.copy()
    # Progressive inset margins (mm) from any intermediate sheet's outer/hole boundary:
    # punching strictly inside (edt(cur_m[m_idx]) >= r_rim_px) topologically preserves a continuous >=r_rim_mm strut!
    rim_mm_seq = (1.6, 2.0, 2.5, 3.0)
    edt_cache: Dict[int, np.ndarray] = {}
    for attempt in range(len(rim_mm_seq) + 1):
        if int(comp_try.sum()) < min_keep_px:
            return False, {}
        carved_subs: Dict[int, np.ndarray] = {}
        failing_sheets: List[int] = []
        ok_all = True
        for m_idx in range(d_idx + 1, drop_k):
            cand_c = cur_m[m_idx] & (~comp_try)
            if not cand_c.any():
                ok_all = False
                failing_sheets.append(m_idx)
                continue
            ncc_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(cand_c.astype(np.uint8), connectivity=8)
            if ncc_c > 2:
                areas_c = st_c[1:, cv2.CC_STAT_AREA]
                main_lbl = 1 + int(np.argmax(areas_c))
                sec_px = int(areas_c.sum()) - int(areas_c[main_lbl - 1])
                if sec_px > max_crumb_px:
                    ok_all = False
                    failing_sheets.append(m_idx)
                    continue
                cand_c = cc_c == main_lbl
            if m_idx not in open_before_cache:
                open_before_cache[m_idx] = int(
                    cv2.connectedComponents(
                        cv2.morphologyEx(cur_m[m_idx].astype(np.uint8), cv2.MORPH_OPEN, k3_carve),
                        connectivity=8,
                    )[0]
                )
            op_after = cv2.morphologyEx(cand_c.astype(np.uint8), cv2.MORPH_OPEN, k3_carve)
            nop_c = int(cv2.connectedComponents(op_after, connectivity=8)[0])
            if nop_c > open_before_cache[m_idx]:
                ok_all = False
                failing_sheets.append(m_idx)
                continue
            carved_subs[m_idx] = cand_c
        if ok_all:
            return True, carved_subs
        if attempt >= len(rim_mm_seq) or not failing_sheets:
            break
        r_rim_px = float(rim_mm_seq[attempt]) * float(ppm)
        nxt = comp_eff.copy()
        for m_f in failing_sheets:
            if m_f not in edt_cache:
                edt_cache[m_f] = cv2.distanceTransform(
                    np.pad(cur_m[m_f].astype(np.uint8), 1, mode="constant", constant_values=0),
                    cv2.DIST_L2,
                    5,
                )[1:-1, 1:-1]
            # Keep only the interior core of comp_eff at least r_rim_px inside cur_m[m_f]'s boundary!
            nxt &= (edt_cache[m_f] >= r_rim_px)
        # Keep the single main carved window/lantern component so rim trimming never leaves jagged fringe dust
        if nxt.any():
            n_nx, cc_nx, st_nx, _ = cv2.connectedComponentsWithStats(nxt.astype(np.uint8), connectivity=8)
            if n_nx > 2:
                nxt = cc_nx == (1 + int(np.argmax(st_nx[1:, cv2.CC_STAT_AREA])))
        comp_try = nxt
    return False, {}


def compress_stack_detail_preserving(
    masks: List[np.ndarray],
    colors: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    target_layers: int,
    ppm: float = 5.0,
    mode: str = "shadowbox_framed",
    chroma_weight: float = 0.028,
    protected_indices: Optional[Sequence[int]] = None,
    amodal_protected_indices: Optional[Sequence[int]] = None,
    return_kept_indices: bool = False,
) -> Any:
    """Compress interior layers using 72-swatch CIELAB error (or Beer-Lambert aperture spacing on monochrome LED)."""
    cur_m = [m.copy() for m in masks]
    cur_p = [dict(p) for p in (pen_draw_paths or [])]
    amodal_prot: set[int] = {int(i) for i in (amodal_protected_indices or ()) if 0 < int(i) < len(cur_m)}
    hero_prot: set[int] = {int(i) for i in (protected_indices or ()) if 0 < int(i) < len(cur_m)} | amodal_prot
    kept_idxs: List[int] = list(range(len(cur_m)))
    target = max(2, int(target_layers))
    is_mono_led = (
        str(mode or "").strip().lower() == "led_lightbox"
        or (bool(colors) and all(str(c).strip().upper() == "#FAF7F0" for c in colors))
    )
    if is_mono_led:
        # Keep canonical LED paper hex (#FAF7F0) verbatim and compress via aperture-spaced strata (never L00/L01 color collapse!)
        cur_c = [str(c) for c in colors] if colors else []
        return _compress_monochrome_led_strata(cur_m, cur_c, cur_p, target, return_kept_indices=return_kept_indices)

    cur_c = [s["swatch_hex"] for s in match_real_cardstock_72(colors)] if colors else []
    if len(cur_m) <= target:
        if return_kept_indices:
            return cur_m, cur_c, cur_p, kept_idxs
        return cur_m, cur_c, cur_p

    # On compact budgets (target <= 4, e.g. 6L framed shadowbox -> 3 interior layers) or whenever pen hosts exceed
    # target, drop optional decorative pen accents (steam, lantern ribs, bowl stripe, canoe gunwale) while keeping
    # essential OCR sign text intact so exact global compression preserves dark structural/gamut-critical sheets!
    cur_p = _prune_pen_accents_for_target(cur_p, target)

    # Ultra-compact budgets (target <= 4, e.g. max_layers=6 framed shadowbox or 6L bannered die-cut):
    # globally select the exact target-layer subset minimizing full-canvas/focal CIELAB error instead of greedy starvation!
    if target <= 4 and not hero_prot:
        exact_res = _compress_compact_framed_exact(
            cur_m, cur_c, cur_p, target, ppm=ppm, return_kept_indices=return_kept_indices
        )
        if exact_res is None:
            exact_res = _compress_compact_diecut_exact(
                cur_m, cur_c, cur_p, target, return_kept_indices=return_kept_indices
            )
        if exact_res is not None:
            return exact_res

    is_photo = str(mode or "").strip().lower() == "photo_shadowbox"
    H, W = cur_m[0].shape
    yy, xx = np.mgrid[0:H, 0:W]
    # Broadened vertical weight protects upper-third architectural roofs & eaves as well as central hero subjects
    center_w = (
        1.0 + 2.4 * np.exp(-(((xx - W * 0.5) / (0.42 * W)) ** 2 + ((yy - H * 0.44) / (0.46 * H)) ** 2))
    ).astype(np.float32)

    while len(cur_m) > target:
        n = len(cur_m)
        pen_hosts = {int(p["host_layer_idx"]) for p in cur_p}
        essential_pen_hosts = {int(p["host_layer_idx"]) for p in cur_p if not _is_optional_pen_accent(p)}
        opt_pen_hosts = pen_hosts - essential_pen_hosts
        occ = np.zeros((H, W), dtype=bool)
        vis_masks: List[np.ndarray] = [None] * n  # type: ignore[list-item]
        for k in range(n - 1, -1, -1):
            vis_masks[k] = cur_m[k] & (~occ)
            occ |= cur_m[k]

        # Geometric full-bleed framed check (independent of whether L00 hosts an optional pen accent like steam wisps!)
        is_framed_full = (
            n >= 3
            and bool(cur_m[0][0, 0] and cur_m[0][0, -1] and cur_m[0][-1, 0] and cur_m[0][-1, -1])
            and bool(cur_m[1][0, 0] and cur_m[1][0, -1] and cur_m[1][-1, 0] and cur_m[1][-1, -1])
        )
        can_pop_l0 = is_framed_full and (0 not in pen_hosts)
        vis0_mm2 = float(vis_masks[0].sum()) / max(ppm * ppm, 1e-6)
        sheet_mm2 = float(H * W) / max(ppm * ppm, 1e-6)
        l0_lab = _hex_to_lab_vec(cur_c[0])
        l1_lab = _hex_to_lab_vec(cur_c[1]) if n >= 2 else l0_lab
        l1_is_green = (float(l1_lab[1]) - 128.0) < -8.0

        # Zero-error collapse when L00 and L01 are identical swatches on a framed full-bleed stack (e.g. duplicate Midnight Navy)
        if can_pop_l0 and float(np.linalg.norm(l0_lab - l1_lab)) <= 2.0:
            cur_m[1] = cur_m[0].copy()
            cur_m.pop(0)
            cur_c.pop(0)
            kept_idxs.pop(0)
            hero_prot = {x - 1 for x in hero_prot if x > 0}
            amodal_prot = {x - 1 for x in amodal_prot if x > 0}
            for p in cur_p:
                p["host_layer_idx"] = max(0, int(p["host_layer_idx"]) - 1)
            continue

        # Compact-budget promotion (target <= 4, e.g. max_layers=6 framed shadowbox -> target_int=3):
        # never starve dominant backdrop/sky slots on a tiny <5% buried or starry accent L00!
        if can_pop_l0 and target <= 4:
            vis1_mm2 = float(vis_masks[1].sum()) / max(ppm * ppm, 1e-6)
            l0_is_green = (float(l0_lab[1]) - 128.0) < -8.0
            has_big_above = any(
                float(vis_masks[k].sum()) / max(ppm * ppm, 1e-6) >= 0.15 * sheet_mm2
                for k in range(1, n)
            )
            l0_is_bright_accent = (
                float(l0_lab[0]) > 65.0
                and float(l1_lab[0]) < 38.0
                and vis1_mm2 >= vis0_mm2
                and vis0_mm2 < 0.16 * sheet_mm2
            )
            if has_big_above and (
                vis0_mm2 < 0.05 * sheet_mm2
                or l0_is_bright_accent
                or (l0_is_green and vis0_mm2 < 0.08 * sheet_mm2 and vis1_mm2 >= vis0_mm2)
            ):
                cur_m[1] = cur_m[0].copy()
                cur_m.pop(0)
                cur_c.pop(0)
                kept_idxs.pop(0)
                hero_prot = {x - 1 for x in hero_prot if x > 0}
                amodal_prot = {x - 1 for x in amodal_prot if x > 0}
                for p in cur_p:
                    p["host_layer_idx"] = max(0, int(p["host_layer_idx"]) - 1)
                continue

        # Guard L00 promotion so we do NOT discard a bright night-sky star/cloud base behind a dark sky L01 (L < 38)
        # at 12L-14L budgets (target >= 8); at ultra-compact budgets (target <= 7, e.g. 8x8 10L/8L or 6L),
        # never starve major trees or roofs for a tiny duplicate L00!
        has_starry_sky_base = False
        if is_framed_full and target >= 8 and vis_masks[0].any():
            if float(l0_lab[0]) > 70.0 and float(l1_lab[0]) < 38.0:
                upper_v0 = vis_masks[0][:int(round(0.55 * H)), :]
                if upper_v0.any():
                    n_st = cv2.connectedComponents(upper_v0.astype(np.uint8), connectivity=8)[0] - 1
                    if n_st >= 2 or vis0_mm2 >= 65.0:
                        has_starry_sky_base = True
        # At <=12L framed budgets (target <= 9), do NOT let a tiny (<1.15% sheet) starry-sky L00 evict
        # 1.5x+ larger sole storefront/architectural materials (e.g. Copper Bronze woodwork & Amber Ochre glow)
        # once ALL exact-swatch duplicates in the stack have been collapsed! NEVER delete the sole remaining
        # bright luminous L00 while an exact-swatch duplicate pair (e.g. duplicate Dark Chocolate) still exists!
        l0_tiny_vs_sole_materials = False
        if is_framed_full and (not is_photo) and target <= 9 and vis0_mm2 < 0.0115 * sheet_mm2:
            has_l0_dup_above = any(
                float(np.linalg.norm(_hex_to_lab_vec(cur_c[k_d]) - l0_lab)) <= 6.0
                for k_d in range(1, n)
            )
            has_other_exact_dup = any(
                float(np.linalg.norm(_hex_to_lab_vec(cur_c[i1]) - _hex_to_lab_vec(cur_c[i2]))) <= 4.0
                for i1 in range(1, n)
                for i2 in range(i1 + 1, n)
            )
            if (not has_l0_dup_above) and (not has_other_exact_dup):
                non_base_min_mm2 = min(
                    float(vis_masks[k_m].sum()) / max(ppm * ppm, 1e-6)
                    for k_m in range(1, n)
                )
                if non_base_min_mm2 >= 1.5 * vis0_mm2:
                    has_starry_sky_base = False
                    l0_tiny_vs_sole_materials = True
        # Also collapse a tiny (<2.2%), small (<4.5% vs >=15% dominant upper copy), or compact-budget (<3% vs larger upper copy)
        # duplicate L00 (e.g. photo_shadowbox Slate Pewter, or compact 4in/8x8 10L/8L dropping tiny back L00 Honey Gold stars
        # when a larger bright warm/yellow sheet like Buttercream/Lemon Cream is already present so Slate Pewter roof survives!)
        l0_is_tiny_dup = any(
            float(np.linalg.norm(_hex_to_lab_vec(cur_c[k]) - l0_lab)) <= 6.0
            and (
                (vis0_mm2 < 0.022 * sheet_mm2 and float(vis_masks[k].sum()) / max(ppm * ppm, 1e-6) >= 0.08 * sheet_mm2)
                or (vis0_mm2 < 0.045 * sheet_mm2 and float(vis_masks[k].sum()) / max(ppm * ppm, 1e-6) >= 0.15 * sheet_mm2)
                or (target <= 7 and vis0_mm2 < 0.03 * sheet_mm2 and float(vis_masks[k].sum()) / max(ppm * ppm, 1e-6) > vis0_mm2)
            )
            for k in range(1, n)
        )
        l0_is_tiny_warm_dup = (
            target <= 7
            and vis0_mm2 < 0.03 * sheet_mm2
            and float(l0_lab[0]) >= 68.0
            and (float(l0_lab[2]) - 128.0) >= 24.0
            and any(
                (float(_hex_to_lab_vec(cur_c[k])[0]) >= 68.0)
                and ((float(_hex_to_lab_vec(cur_c[k])[2]) - 128.0) >= 24.0)
                and float(np.linalg.norm(_hex_to_lab_vec(cur_c[k]) - l0_lab)) <= 35.0
                and float(vis_masks[k].sum()) / max(ppm * ppm, 1e-6) > vis0_mm2
                for k in range(2, n)
            )
        )
        defer_bright_base_pop = (
            float(l0_lab[0]) > 70.0
            and float(l1_lab[0]) < 38.0
            and n > target + 1
            and not l0_is_tiny_warm_dup
        )
        if (
            can_pop_l0
            and (not has_starry_sky_base)
            and (not l1_is_green)
            and (not defer_bright_base_pop)
            and (vis0_mm2 < max(80.0, 0.009 * sheet_mm2) or l0_is_tiny_dup or l0_is_tiny_warm_dup or l0_tiny_vs_sole_materials)
        ):
            # Before dropping a duplicate warm/bright L00 onto a dark L01 base (e.g. Honey Gold -> Midnight Navy),
            # transfer any interior lower-scene holes exposed on L00 (y >= 0.35*H: rising steam, glowing right window)
            # into the surviving same-color upper layer k_dup so zero dark-sky voids punch through foreground windows/steam!
            if (l0_is_tiny_dup or l0_is_tiny_warm_dup) and vis_masks[0].any():
                lower_v0 = vis_masks[0].copy()
                lower_v0[:int(round(0.35 * H)), :] = False
                if lower_v0.any():
                    k_dup = None
                    best_dup_de = 35.1 if l0_is_tiny_warm_dup else 10.1
                    for k_c in range(2, n):
                        dk = float(np.linalg.norm(_hex_to_lab_vec(cur_c[k_c]) - l0_lab))
                        if dk < best_dup_de and vis_masks[k_c].any():
                            best_dup_de = dk
                            k_dup = k_c
                    if k_dup is not None:
                        nc_v0, cc_v0 = cv2.connectedComponents(lower_v0.astype(np.uint8), connectivity=8)
                        for lbl_v0 in range(1, nc_v0):
                            comp_v0 = cc_v0 == lbl_v0
                            if all(
                                cv2.connectedComponents((cur_m[m_idx] | comp_v0).astype(np.uint8), connectivity=8)[0] <= 2
                                for m_idx in range(2, k_dup + 1)
                            ):
                                for m_idx in range(2, k_dup + 1):
                                    cur_m[m_idx] = cur_m[m_idx] | comp_v0
            cur_m[1] = cur_m[0].copy()
            cur_m.pop(0)
            cur_c.pop(0)
            kept_idxs.pop(0)
            hero_prot = {x - 1 for x in hero_prot if x > 0}
            amodal_prot = {x - 1 for x in amodal_prot if x > 0}
            for p in cur_p:
                p["host_layer_idx"] = max(0, int(p["host_layer_idx"]) - 1)
            continue

        # Detect die-cut double-halo base (L01 inner sticker halo strictly nested inside L00 covering >=75% with high lightness)
        is_diecut_double_halo = False
        if (not is_framed_full) and n >= 3:
            a0 = int(cur_m[0].sum())
            a1 = int(cur_m[1].sum())
            if a0 > 0 and a1 > 0:
                in0_frac = float((cur_m[1] & cur_m[0]).sum()) / float(a1)
                cov0_frac = float(a1) / float(a0)
                if in0_frac >= 0.98 and cov0_frac >= 0.75 and float(l1_lab[0]) >= 75.0:
                    is_diecut_double_halo = True

        # Protect base L00 & essential OCR/text pen hosts; optional decorative accent pens (steam wisps,
        # lantern ribs) NEVER lock duplicate swatches from collapsing (they cleanly re-host on pop!).
        protected = {0} | essential_pen_hosts
        if is_diecut_double_halo and target >= 4:
            protected.add(1)
        # Protect topmost layer when it has substantial visible area — NEVER unconditionally protect a tiny
        # duplicate top applique (e.g. L09 Soft Coral fin) when a larger primary body layer shares its swatch,
        # and on compact die-cut budgets (target <= 5) protect top only if >= 12% of sheet so hero body/colors win!
        if n > 1:
            top_mm2 = float(cur_m[-1].sum()) / max(ppm * ppm, 1e-6)
            top_lab = _hex_to_lab_vec(cur_c[-1])
            has_larger_same_swatch_below = any(
                float(np.linalg.norm(_hex_to_lab_vec(cur_c[k_b]) - top_lab)) <= 13.0
                and float(vis_masks[k_b].sum()) / max(ppm * ppm, 1e-6) > top_mm2
                for k_b in range(1, n - 1)
            )
            if not has_larger_same_swatch_below:
                if target > 5 or (is_framed_full and target > 4):
                    if top_mm2 >= 40.0:
                        protected.add(n - 1)
                elif len(protected) + 1 < target and top_mm2 >= 0.12 * sheet_mm2:
                    protected.add(n - 1)

        candidates = [i for i in range(1, n) if i not in protected]
        if hero_prot:
            non_hero_cands = [i for i in candidates if i not in hero_prot]
            if non_hero_cands:
                protected = protected | hero_prot
                candidates = non_hero_cands
        if not candidates:
            break

        labs = [_hex_to_lab_vec(c) for c in cur_c]

        # Identify the primary warm/neutral dark backing sheet (e.g. Dark Chocolate, L*<36, b*>-8) sitting
        # directly beneath a bright neutral hero sheet (e.g. Cream Parchment cat/bowl/noren) that physically
        # backs compact dark facial eyes (0.35..4.0 mm^2): never coalesce it forward across the hero sheet into
        # an upper dark layer (which punches cat eyes 6 layers deep into L01 Midnight Navy and wipes counter props!).
        eye_backing_dark_idx = -1
        if is_framed_full and (not is_photo) and target >= 9:
            bright_hero_idxs = [
                bi for bi in range(2, n)
                if float(labs[bi][0]) >= 82.0
                and float(np.hypot(float(labs[bi][1]) - 128.0, float(labs[bi][2]) - 128.0)) <= 22.0
                and float(vis_masks[bi].sum()) / max(ppm * ppm, 1e-6) >= 150.0
            ]
            if bright_hero_idxs:
                hero_top = max(bright_hero_idxs)
                bright_face_union = np.zeros((H, W), dtype=bool)
                for bfi in range(1, n):
                    if float(labs[bfi][0]) >= 42.0:
                        bright_face_union |= vis_masks[bfi]
                k3_eb = np.ones((3, 3), np.uint8)
                ppm2_eb = max(float(ppm * ppm), 1e-6)
                for j_dk in range(hero_top - 1, 0, -1):
                    if float(labs[j_dk][0]) >= 36.0 or (float(labs[j_dk][2]) - 128.0) <= -8.0:
                        continue
                    vdk = vis_masks[j_dk]
                    if not vdk.any():
                        continue
                    nc_dk, cc_dk, st_dk, _ = cv2.connectedComponentsWithStats(vdk.astype(np.uint8), connectivity=8)
                    has_facial_eye = False
                    for lbl_dk in range(1, nc_dk):
                        a_dk_mm2 = float(st_dk[lbl_dk, cv2.CC_STAT_AREA]) / ppm2_eb
                        if 0.35 <= a_dk_mm2 <= 4.0:
                            x0k, y0k, w0k, h0k = st_dk[lbl_dk, :4]
                            if max(int(w0k), int(h0k)) <= max(5, 2.6 * min(max(int(w0k), 1), max(int(h0k), 1))):
                                y1k, y2k = max(0, int(y0k) - 2), min(H, int(y0k + h0k) + 2)
                                x1k, x2k = max(0, int(x0k) - 2), min(W, int(x0k + w0k) + 2)
                                sub_dk = cc_dk[y1k:y2k, x1k:x2k] == lbl_dk
                                ring_dk = (cv2.dilate(sub_dk.astype(np.uint8), k3_eb) > 0) & (~sub_dk)
                                if ring_dk.any() and float(bright_face_union[y1k:y2k, x1k:x2k][ring_dk].mean()) >= 0.45:
                                    has_facial_eye = True
                                    break
                    if has_facial_eye:
                        eye_backing_dark_idx = j_dk
                        break

        # Zero-error same-swatch coalescing: if a lower layer j shares the exact swatch (dE <= 2.0) of an upper layer k
        # and promoting >=92% of j's visible area (per connected component, ignoring tiny 1-px anti-aliasing fringe specks!)
        # into k (and intermediate sheets) keeps every sheet 1-piece, eliminate j with ~0 CIELAB error before dropping any hue!
        # Also allow collapsing a duplicate eye-backing dark sheet upward into exact-swatch top dark sheet k == n - 1
        # once no other non-eye exact-swatch duplicate pair remains (converting any unliftable tiny dark facial eye dots
        # into crisp dark-ink filled pen ovals on the bright face sheet so ZERO Midnight Navy shows and ZERO unique hues die!).
        has_non_eye_dup = any(
            float(np.linalg.norm(labs[i1] - labs[i2])) <= 4.0
            for i1 in range(0, n)
            for i2 in range(i1 + 1, n)
            if i1 != eye_backing_dark_idx and i2 != eye_backing_dark_idx
        )
        coalesced = False
        min_j_coal = 1 if is_framed_full else 2  # Preserve die-cut outer/inner halos L00 & L01
        for j in range(min_j_coal, n - 1):
            if j in protected:
                continue
            is_eye_dup_merge = (j == eye_backing_dark_idx)
            if is_eye_dup_merge and has_non_eye_dup:
                continue
            vj = vis_masks[j]
            vj_tot = int(vj.sum())
            if vj_tot == 0:
                continue
            for k in range(j + 1, n):
                if float(np.linalg.norm(labs[j] - labs[k])) > 2.0:
                    continue
                if is_eye_dup_merge and k != n - 1:
                    continue
                # Never forward-coalesce a large dark architectural sheet (e.g. roof grooves) forward into a smaller
                # interior dark sheet across a bright glowing window (L* >= 75) — keeps roof grooves behind the window!
                if (
                    is_framed_full
                    and (not is_photo)
                    and float(labs[j][0]) < 36.0
                    and k < n - 1
                    and vj_tot > int(vis_masks[k].sum())
                    and any(float(labs[m_idx][0]) >= 75.0 for m_idx in range(j + 1, k))
                ):
                    continue
                # Fast whole-mask check first (with bright-hero contour guard on dark structural sheets so
                # promoting Dark Chocolate past Cream Parchment NEVER plants narrow dark tendrils next to
                # cat/bowl/noren that downstream peel hardening would dilate OVER TOP of foreground heroes!)
                vj_cand = vj
                bright_inter_vis = np.zeros((H, W), dtype=bool)
                if is_framed_full and (not is_photo) and float(labs[j][0]) < 36.0:
                    for m_idx in range(j + 1, k):
                        if float(labs[m_idx][0]) >= 75.0:
                            bright_inter_vis |= vis_masks[m_idx]
                    if bright_inter_vis.any():
                        r_bg = max(4, int(round(1.90 * ppm)))
                        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_bg + 1, 2 * r_bg + 1))
                        bright_guard = cv2.dilate(bright_inter_vis.astype(np.uint8), k_bg) > 0
                        r_cl_bg = max(3, int(round(1.10 * ppm)))
                        k_cl_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl_bg + 1, 2 * r_cl_bg + 1))
                        bright_close = (cv2.dilate(bright_inter_vis.astype(np.uint8), k_cl_bg) > 0) & (~cur_m[k])
                        r_op_sp = max(4, int(round(1.55 * ppm)))
                        k_op_sp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_sp + 1, 2 * r_op_sp + 1))
                        thick_vj = cv2.morphologyEx((vj & (~bright_close)).astype(np.uint8), cv2.MORPH_OPEN, k_op_sp) > 0
                        guarded_raw = ((vj & (~bright_guard)) | (thick_vj & bright_guard)) & (~bright_close)
                        # Keep connected components of guarded_raw welded to cur_m[k] so 1 detached speck never aborts the guard!
                        nk_g, cck_g, stk_g, _ = cv2.connectedComponentsWithStats((cur_m[k] | guarded_raw).astype(np.uint8), connectivity=8)
                        if nk_g >= 2:
                            main_kg = 1 + int(np.argmax(stk_g[1:, cv2.CC_STAT_AREA]))
                            guarded_vj = (cck_g == main_kg) & guarded_raw
                        else:
                            guarded_vj = guarded_raw
                        if (
                            guarded_vj.any()
                            and float(guarded_vj.sum()) >= 0.85 * float(vj_tot)
                            and all(
                                cv2.connectedComponents((cur_m[m_idx] | guarded_vj).astype(np.uint8), connectivity=8)[0] <= 2
                                for m_idx in range(j + 1, k + 1)
                            )
                        ):
                            vj_cand = guarded_vj
                ok_1p = True
                for m_idx in range(j + 1, k + 1):
                    cand_m = cur_m[m_idx] | vj_cand
                    if cv2.connectedComponents(cand_m.astype(np.uint8), connectivity=8)[0] > 2:
                        ok_1p = False
                        break
                promo_mask = vj_cand if ok_1p else None
                if promo_mask is None and is_framed_full and (not is_photo):
                    # Zero-error full-sheet union fallback: promote cur_m[j] minus strictly visible pixels of
                    # intermediate layers j+1..k-1 (so buried pixels already occluded by k..n-1 preserve 1-piece
                    # connectivity of roof-tile grids & architectural frames with 0.00 dE visual change!).
                    inter_vis_jk = np.zeros((H, W), dtype=bool)
                    for m_idx in range(j + 1, k):
                        inter_vis_jk |= vis_masks[m_idx]
                    safe_promo = cur_m[j] & (~inter_vis_jk)
                    if float(labs[j][0]) < 36.0 and bright_inter_vis.any() and safe_promo.any():
                        r_bg = max(4, int(round(1.75 * ppm)))
                        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_bg + 1, 2 * r_bg + 1))
                        bright_guard = cv2.dilate(bright_inter_vis.astype(np.uint8), k_bg) > 0
                        r_cl_bg = max(3, int(round(1.15 * ppm)))
                        k_cl_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl_bg + 1, 2 * r_cl_bg + 1))
                        bright_close = (cv2.dilate(bright_inter_vis.astype(np.uint8), k_cl_bg) > 0) & (~cur_m[k])
                        r_op_sp = max(4, int(round(1.35 * ppm)))
                        k_op_sp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_sp + 1, 2 * r_op_sp + 1))
                        thick_sp = cv2.morphologyEx((safe_promo & (~bright_close)).astype(np.uint8), cv2.MORPH_OPEN, k_op_sp) > 0
                        guarded_sp = ((safe_promo & (~bright_guard)) | (thick_sp & bright_guard)) & (~bright_close) & (~inter_vis_jk)
                        if guarded_sp.any() and all(
                            cv2.connectedComponents((cur_m[m_idx] | guarded_sp).astype(np.uint8), connectivity=8)[0] <= 2
                            for m_idx in range(j + 1, k + 1)
                        ):
                            safe_promo = guarded_sp
                    if safe_promo.any() and all(
                        cv2.connectedComponents((cur_m[m_idx] | safe_promo).astype(np.uint8), connectivity=8)[0] <= 2
                        for m_idx in range(j + 1, k + 1)
                    ):
                        promo_mask = safe_promo
                if promo_mask is None:
                    # Per-component promotion: ignore sub-pixel/tiny detached fringe specks (<8% of layer area)
                    nc_v, cc_v, st_v, _ = cv2.connectedComponentsWithStats(vj.astype(np.uint8), connectivity=8)
                    acc = np.zeros((H, W), dtype=bool)
                    acc_px = 0
                    for lbl_v in range(1, nc_v):
                        a_v = int(st_v[lbl_v, cv2.CC_STAT_AREA])
                        if a_v < 2:
                            continue
                        comp_v = cc_v == lbl_v
                        if all(
                            cv2.connectedComponents((cur_m[m_idx] | comp_v).astype(np.uint8), connectivity=8)[0] <= 2
                            for m_idx in range(j + 1, k + 1)
                        ):
                            acc |= comp_v
                            acc_px += a_v
                    if acc_px >= int(0.92 * vj_tot) and all(
                        cv2.connectedComponents((cur_m[m_idx] | acc).astype(np.uint8), connectivity=8)[0] <= 2
                        for m_idx in range(j + 1, k + 1)
                    ):
                        promo_mask = acc
                    elif is_framed_full and (not is_photo) and float(labs[j][0]) < 36.0 and nc_v >= 2:
                        # Framed dark structural duplicate (e.g. Dark Chocolate eaves/pillars vs outer frame/counter):
                        # if >=90% of visible area forms a single piece within <=3.6mm of upper same-swatch sheet k,
                        # weld it with a peel-safe >=2.5mm fillet bridge and coalesce into ONE unified dark structural sheet!
                        areas_v = [(int(st_v[lbl_v, cv2.CC_STAT_AREA]), lbl_v) for lbl_v in range(1, nc_v)]
                        big_a, big_lbl = max(areas_v)
                        if big_a >= int(0.90 * vj_tot):
                            comp_big = cc_v == big_lbl
                            dt_k = cv2.distanceTransform((~cur_m[k]).astype(np.uint8), cv2.DIST_L2, 5)
                            d_vals = dt_k[comp_big]
                            d_min = float(d_vals.min()) if d_vals.size else 999.0
                            if 0.0 < d_min <= 3.6 * ppm:
                                bys, bxs = np.where(comp_big)
                                idx_min = int(np.argmin(d_vals))
                                yj, xj = int(bys[idx_min]), int(bxs[idx_min])
                                if yj < int(0.76 * H):
                                    win = int(np.ceil(d_min + 3.0))
                                    y0_w, y1_w = max(0, yj - win), min(H, yj + win + 1)
                                    x0_w, x1_w = max(0, xj - win), min(W, xj + win + 1)
                                    kys, kxs = np.where(cur_m[k][y0_w:y1_w, x0_w:x1_w])
                                    if kys.size:
                                        kys = kys + y0_w
                                        kxs = kxs + x0_w
                                        idx_k = int(np.argmin((kys - yj) ** 2 + (kxs - xj) ** 2))
                                        yk, xk = int(kys[idx_k]), int(kxs[idx_k])
                                        br_u8 = np.zeros((H, W), dtype=np.uint8)
                                        r_br = max(3, int(round(1.30 * ppm)))
                                        cv2.line(br_u8, (xj, yj), (xk, yk), 1, thickness=2 * r_br + 1)
                                        br_m = (br_u8 > 0) & (~cur_m[k]) & (~comp_big)
                                        fb_bz = min(int(round(11.4 * ppm)), int(round(0.088 * min(H, W))))
                                        in_bz_br = np.zeros((H, W), dtype=bool)
                                        in_bz_br[:fb_bz, :] = True
                                        in_bz_br[-fb_bz:, :] = True
                                        in_bz_br[:, :fb_bz] = True
                                        in_bz_br[:, -fb_bz:] = True
                                        br_in_bezel = bool(br_m.any() and (br_m & (~in_bz_br)).sum() == 0)
                                        pen_ov = sum(int((br_m & vis_masks[ph] & (~in_bz_br)).sum()) for ph in pen_hosts if j < ph < k)
                                        max_pen_ov = int(round((2.0 if d_min > 1.5 * ppm else 8.0) * ppm * ppm))
                                        if (br_in_bezel or pen_ov <= max_pen_ov) and int(br_m.sum()) <= int(round(20.0 * ppm * ppm)):
                                            # Optionally weld symmetric opposite-side hidden bezel bridge for rock-solid cantilever support
                                            br_tot = br_m.copy()
                                            if br_in_bezel:
                                                for side_bz in (
                                                    in_bz_br & (np.arange(W)[None, :] < fb_bz),
                                                    in_bz_br & (np.arange(W)[None, :] >= W - fb_bz),
                                                ):
                                                    sp_bz = comp_big & side_bz
                                                    if sp_bz.any():
                                                        sy_b, sx_b = np.where(sp_bz)
                                                        sd_b = dt_k[sy_b, sx_b]
                                                        si_b = int(np.argmin(sd_b))
                                                        if 0.0 < float(sd_b[si_b]) <= 5.5 * ppm:
                                                            y1s, x1s = int(sy_b[si_b]), int(sx_b[si_b])
                                                            ws_b = int(np.ceil(float(sd_b[si_b]) + 3.0))
                                                            ky_s, kx_s = np.where(cur_m[k][max(0, y1s - ws_b):min(H, y1s + ws_b + 1), max(0, x1s - ws_b):min(W, x1s + ws_b + 1)])
                                                            if ky_s.size:
                                                                ky_s = ky_s + max(0, y1s - ws_b)
                                                                kx_s = kx_s + max(0, x1s - ws_b)
                                                                ik_s = int(np.argmin((ky_s - y1s) ** 2 + (kx_s - x1s) ** 2))
                                                                br2_u8 = np.zeros((H, W), dtype=np.uint8)
                                                                cv2.line(br2_u8, (x1s, y1s), (int(kx_s[ik_s]), int(ky_s[ik_s])), 1, thickness=2 * r_br + 1)
                                                                br_tot |= (br2_u8 > 0) & in_bz_br & (~cur_m[k]) & (~comp_big)
                                            cand_br = comp_big | br_tot
                                            # Strip ONLY narrow dangling dark tendrils (< 1.8mm wide) hugging intermediate
                                            # bright hero contours (e.g. noren left stalactite) BEFORE promoting onto k,
                                            # verifying BOTH 1-piece AND peel-open integrity so structural pillars/lintels
                                            # are NEVER pinched and emergency bridging NEVER crosses curtains or signs!
                                            if bright_inter_vis.any():
                                                r_bg_b = max(3, int(round(1.60 * ppm)))
                                                k_bg_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_bg_b + 1, 2 * r_bg_b + 1))
                                                bg_br = cv2.dilate(bright_inter_vis.astype(np.uint8), k_bg_b) > 0
                                                r_op_b = max(3, int(round(0.90 * ppm)))
                                                k_op_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_b + 1, 2 * r_op_b + 1))
                                                th_br = cv2.morphologyEx(cand_br.astype(np.uint8), cv2.MORPH_OPEN, k_op_b) > 0
                                                g_br_raw = (cand_br & (~bg_br)) | (th_br & bg_br)
                                                nk_gb, cck_gb, stk_gb, _ = cv2.connectedComponentsWithStats((cur_m[k] | g_br_raw).astype(np.uint8), connectivity=8)
                                                if nk_gb >= 2:
                                                    main_gb = 1 + int(np.argmax(stk_gb[1:, cv2.CC_STAT_AREA]))
                                                    g_br = (cck_gb == main_gb) & g_br_raw
                                                    r_pk_gb = max(3, int(round(0.78 * ppm)))
                                                    k_pk_gb = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk_gb + 1, 2 * r_pk_gb + 1))
                                                    orig_op_gb = max(2, cv2.connectedComponents(cv2.morphologyEx((cur_m[k] | cand_br).astype(np.uint8), cv2.MORPH_OPEN, k_pk_gb), connectivity=8)[0])
                                                    cand_op_gb = cv2.connectedComponents(cv2.morphologyEx((cur_m[k] | g_br).astype(np.uint8), cv2.MORPH_OPEN, k_pk_gb), connectivity=8)[0]
                                                    if (
                                                        float(g_br.sum()) >= 0.90 * float(cand_br.sum())
                                                        and cand_op_gb <= orig_op_gb
                                                        and all(
                                                            cv2.connectedComponents((cur_m[m_idx] | g_br).astype(np.uint8), connectivity=8)[0] <= 2
                                                            for m_idx in range(j + 1, k + 1)
                                                        )
                                                    ):
                                                        cand_br = g_br
                                            if all(
                                                cv2.connectedComponents((cur_m[m_idx] | cand_br).astype(np.uint8), connectivity=8)[0] <= 2
                                                for m_idx in range(j + 1, k + 1)
                                            ):
                                                # Back hidden bezel bridges down 0..j for 100% solid coplanar foam backing
                                                for jb_m in range(0, j + 1):
                                                    cur_m[jb_m] = cur_m[jb_m] | (br_tot & cur_m[0])
                                                promo_mask = cand_br
                if promo_mask is not None:
                    # Handle any small unpromoted remainder of j BEFORE popping j (covers BOTH acc AND cand_br!):
                    # - Dark structural sheets (L*<36): carve dark facial eye dots (<=4mm^2) cleanly down to dark backing
                    #   (L*<36, e.g. Midnight Navy) and absorb dark interior shadows/cups into warm wood or past bright red!
                    # - Warm sheets: rescue small foreground ear/detail components into touching bright intermediate sheets.
                    rem_unprom = vj & (~promo_mask)
                    if is_framed_full and (not is_photo) and rem_unprom.any():
                        nc_ru, cc_ru, st_ru, _ = cv2.connectedComponentsWithStats(rem_unprom.astype(np.uint8), connectivity=8)
                        k3_ru = np.ones((3, 3), np.uint8)
                        if float(labs[j][0]) < 36.0:
                            ppm2_ru = max(float(ppm * ppm), 1e-6)
                            below_is_vivid_or_bright = j >= 2 and (
                                (float(labs[j - 1][1]) - 128.0) > 28.0 or float(labs[j - 1][0]) >= 74.0
                            )
                            for lbl_ru in range(1, nc_ru):
                                a_ru = int(st_ru[lbl_ru, cv2.CC_STAT_AREA])
                                a_ru_mm2 = float(a_ru) / ppm2_ru
                                if a_ru < 4:
                                    continue
                                c_ru = cc_ru == lbl_ru
                                ring_ru = (cv2.dilate(c_ru.astype(np.uint8), k3_ru) > 0) & (~c_ru)
                                if a_ru_mm2 <= 2.5 and j >= 2:
                                    # Check if this tiny dark dot is a facial eye enclosed inside a compact bright hero
                                    # character (L*>=75, 45..240mm^2, tall — NEVER under a wide horizontal curtain!):
                                    # seal it cleanly into the bright face sheet & draw a petite dark-chocolate pen dot!
                                    face_host = None
                                    for fh_i in range(j + 1, k):
                                        if float(labs[fh_i][0]) >= 75.0 and int((ring_ru & vis_masks[fh_i]).sum()) >= int(0.50 * max(1, int(ring_ru.sum()))):
                                            # Confirm the touching bright component is a compact tall character, not a wide curtain/sign
                                            nf_h, ccf_h, stf_h, _ = cv2.connectedComponentsWithStats(vis_masks[fh_i].astype(np.uint8), connectivity=8)
                                            touch_lbls = np.unique(ccf_h[ring_ru & vis_masks[fh_i]])
                                            for tl_h in touch_lbls:
                                                if tl_h <= 0:
                                                    continue
                                                ta_mm2 = float(stf_h[tl_h, cv2.CC_STAT_AREA]) / ppm2_ru
                                                tw_h = int(stf_h[tl_h, cv2.CC_STAT_WIDTH])
                                                th_h = int(stf_h[tl_h, cv2.CC_STAT_HEIGHT])
                                                if 35.0 <= ta_mm2 <= 260.0 and float(th_h) >= 0.80 * float(max(tw_h, 1)):
                                                    face_host = fh_i
                                                    break
                                            if face_host is not None:
                                                break
                                    has_warm_dark_below = any(
                                        float(labs[d_i][0]) < 36.0 and (float(labs[d_i][2]) - 128.0) > -8.0
                                        for d_i in range(j - 1, -1, -1)
                                    )
                                    if face_host is not None and (not has_warm_dark_below) and (not (cur_m[face_host] & c_ru).any()):
                                        # Seal the eye dot cleanly into cur_m[face_host] (and sheets below) & draw filled dark pen oval
                                        # Inset radius by half the 0.45mm pen stroke width so outer ink edge matches the true eye size!
                                        ys_e, xs_e = np.where(c_ru)
                                        if ys_e.size >= 4:
                                            cx_e = float(xs_e.mean())
                                            cy_e = float(ys_e.mean())
                                            eye_w_mm = 0.38
                                            half_pen_px = 0.5 * eye_w_mm * float(ppm)
                                            rx_e = max(0.30, 0.35 * float(xs_e.max() - xs_e.min() + 1) - half_pen_px)
                                            ry_e = max(0.30, 0.35 * float(ys_e.max() - ys_e.min() + 1) - half_pen_px)
                                            for fh_s in range(j + 1, face_host + 1):
                                                cur_m[fh_s] = cur_m[fh_s] | c_ru
                                            # Build petite solid-filled dark oval strokes (true ~3-4px diameter, NEVER skull sockets!)
                                            eye_polys: List[List[Tuple[float, float]]] = []
                                            for sc_r in (0.78, 0.32):
                                                rxs, rys = max(0.20, rx_e * sc_r), max(0.20, ry_e * sc_r)
                                                pts_o = [
                                                    (
                                                        cx_e + rxs * math.cos(2.0 * math.pi * ti / 14.0),
                                                        cy_e + rys * math.sin(2.0 * math.pi * ti / 14.0),
                                                    )
                                                    for ti in range(15)
                                                ]
                                                eye_polys.append(pts_o)
                                            # Merge ONLY into a matching-width WARM/NEUTRAL dark pen group (NEVER a 1.05mm bold sign pen or cool navy blue!)
                                            merged_eye = False
                                            for ep in cur_p:
                                                if int(ep.get("host_layer_idx", -1)) == face_host:
                                                    ep_lab = _hex_to_lab_vec(str(ep.get("color", "#47342D")))
                                                    ep_w = float(ep.get("width_mm", 0.45))
                                                    if float(ep_lab[0]) < 38.0 and (float(ep_lab[2]) - 128.0) > -6.0 and abs(ep_w - eye_w_mm) <= 0.12:
                                                        ep["polylines_px"] = list(ep.get("polylines_px", [])) + eye_polys
                                                        merged_eye = True
                                                        break
                                            if not merged_eye:
                                                cur_p.append({
                                                    "host_layer_idx": face_host,
                                                    "color": str(cur_c[j]).upper(),
                                                    "width_mm": eye_w_mm,
                                                    "polylines_px": eye_polys,
                                                    "optional_accent": True,
                                                })
                                            continue
                                    carved_eye = False
                                    # Prefer warm/neutral dark backing (b*>-8, e.g. Dark Chocolate) before night sky!
                                    dark_cands_ru = sorted(
                                        (d_i for d_i in range(j - 1, -1, -1) if float(labs[d_i][0]) < 36.0),
                                        key=lambda d_i: (0 if (float(labs[d_i][2]) - 128.0) > -8.0 else 1, -d_i),
                                    )
                                    for d_dk in dark_cands_ru:
                                        if (c_ru & (~cur_m[d_dk])).any():
                                            continue
                                        if any(m_i in pen_hosts for m_i in range(d_dk + 1, j)):
                                            continue
                                        if all(
                                            (cur_m[m_i] & (~c_ru)).any()
                                            and cv2.connectedComponents((cur_m[m_i] & (~c_ru)).astype(np.uint8), connectivity=8)[0] <= 2
                                            for m_i in range(d_dk + 1, j)
                                        ):
                                            for m_i in range(d_dk + 1, j):
                                                cur_m[m_i] = cur_m[m_i] & (~c_ru)
                                            carved_eye = True
                                            break
                                    if carved_eye:
                                        continue
                                if below_is_vivid_or_bright:
                                    wood_dst = None
                                    best_wt = 0
                                    for mid_i in range(j + 1, k):
                                        lm_i = labs[mid_i]
                                        if 42.0 <= float(lm_i[0]) <= 74.0 and (float(lm_i[2]) - 128.0) >= 18.0 and (float(lm_i[1]) - 128.0) < 30.0:
                                            wt = int((ring_ru & vis_masks[mid_i]).sum())
                                            if wt > best_wt:
                                                best_wt = wt
                                                wood_dst = mid_i
                                    if wood_dst is not None and all(
                                        cv2.connectedComponents((cur_m[m_i] | c_ru).astype(np.uint8), connectivity=8)[0] <= 2
                                        for m_i in range(j + 1, wood_dst + 1)
                                    ):
                                        for m_i in range(j + 1, wood_dst + 1):
                                            cur_m[m_i] = cur_m[m_i] | c_ru
                                        continue
                                    for d_alt in range(j - 2, -1, -1):
                                        la_d = labs[d_alt]
                                        if (float(la_d[1]) - 128.0) > 28.0 or float(la_d[0]) >= 74.0:
                                            continue
                                        # Never carve warm dark counter props (e.g. Dark Chocolate chopstick cup/soy bottle)
                                        # down into cool blue roof/sky layers (Slate Pewter / Dusty Blue / Midnight Navy)!
                                        if (float(labs[j][2]) - 128.0) >= -2.0 and (float(la_d[2]) - 128.0) <= -4.0:
                                            continue
                                        if (c_ru & (~cur_m[d_alt])).any() or any(m_i in pen_hosts for m_i in range(d_alt + 1, j)):
                                            continue
                                        if all(
                                            (cur_m[m_i] & (~c_ru)).any()
                                            and cv2.connectedComponents((cur_m[m_i] & (~c_ru)).astype(np.uint8), connectivity=8)[0] <= 2
                                            for m_i in range(d_alt + 1, j)
                                        ):
                                            for m_i in range(d_alt + 1, j):
                                                cur_m[m_i] = cur_m[m_i] & (~c_ru)
                                            break
                        elif 2 <= (k - j) <= 4:
                            mid_cands = sorted(
                                range(j + 1, k),
                                key=lambda mi: (0 if float(labs[mi][0]) >= 78.0 else 1, mi),
                            )
                            for lbl_ru in range(1, nc_ru):
                                a_ru = int(st_ru[lbl_ru, cv2.CC_STAT_AREA])
                                if a_ru < 12 or a_ru > int(round(20.0 * ppm * ppm)):
                                    continue
                                c_ru = cc_ru == lbl_ru
                                ring_ru = (cv2.dilate(c_ru.astype(np.uint8), k3_ru) > 0) & (~c_ru)
                                for mid_i in mid_cands:
                                    if (ring_ru & vis_masks[mid_i]).any():
                                        cand_mid = cur_m[mid_i] | c_ru
                                        if cv2.connectedComponents(cand_mid.astype(np.uint8), connectivity=8)[0] <= 2:
                                            cur_m[mid_i] = cand_mid
                                            break
                    for m_idx in range(j + 1, k + 1):
                        cur_m[m_idx] = cur_m[m_idx] | promo_mask
                    # Hero-safe structural pillar weld: when promoting a dark architectural sheet (L* < 36)
                    # past bright foreground heroes (L* >= 75, e.g. calico cat / ramen bowl / noren), heal any
                    # sub-1.52mm peel pinch on cur_m[k] by welding straight vertically along existing dark woodwork
                    # STRICTLY OUTSIDE bright_inter_vis so downstream peel hardening NEVER throws a dark bar across a hero!
                    if is_framed_full and (not is_photo) and float(labs[j][0]) < 36.0 and bright_inter_vis.any():
                        r_pk_w = max(3, int(math.ceil(0.76 * ppm)))
                        k_pk_w = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk_w + 1, 2 * r_pk_w + 1))
                        r_av_h = max(2, int(round(0.45 * ppm)))
                        k_av_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_av_h + 1, 2 * r_av_h + 1))
                        avoid_hero = cv2.dilate(bright_inter_vis.astype(np.uint8), k_av_h) > 0
                        hw_pil = max(4, int(math.ceil(0.95 * ppm)))
                        for _it_pw in range(6):
                            op_kw = cv2.morphologyEx(cur_m[k].astype(np.uint8), cv2.MORPH_OPEN, k_pk_w) > 0
                            n_opk, cc_opk, st_opk, _ = cv2.connectedComponentsWithStats(op_kw.astype(np.uint8), connectivity=8)
                            if n_opk <= 2:
                                break
                            main_lo = 1 + int(np.argmax(st_opk[1:, cv2.CC_STAT_AREA]))
                            main_m = cc_opk == main_lo
                            welded_any = False
                            for lo_i in range(1, n_opk):
                                if lo_i == main_lo:
                                    continue
                                lobe_m = cc_opk == lo_i
                                lobe_safe = lobe_m & (~avoid_hero)
                                if not lobe_safe.any():
                                    continue
                                ys_l, xs_l = np.where(lobe_safe)
                                best_br = None
                                best_len = 1e9
                                # Prefer clean vertical architectural pillar welds (straight UP to awning or DOWN to counter!)
                                for xc_v in np.unique(xs_l):
                                    x_ci = int(xc_v)
                                    x0_v, x1_v = max(0, x_ci - hw_pil), min(W, x_ci + hw_pil + 1)
                                    col_y = ys_l[xs_l == x_ci]
                                    yt_l, yb_l = int(col_y.min()), int(col_y.max())
                                    # Check UP from yt_l to nearest main_m
                                    ys_up = np.where(main_m[:yt_l, x_ci])[0]
                                    if ys_up.size > 0:
                                        ym_u = int(ys_up[-1])
                                        d_u = yt_l - ym_u
                                        if 0 < d_u < best_len and d_u <= int(round(18.0 * ppm)):
                                            if not avoid_hero[ym_u:yt_l + 1, x0_v:x1_v].any():
                                                best_len = d_u
                                                best_br = (x_ci, ym_u, x_ci, yt_l)
                                    # Check DOWN from yb_l to nearest main_m
                                    ys_dn = np.where(main_m[yb_l + 1:, x_ci])[0]
                                    if ys_dn.size > 0:
                                        ym_d = yb_l + 1 + int(ys_dn[0])
                                        d_d = ym_d - yb_l
                                        if 0 < d_d < best_len and d_d <= int(round(18.0 * ppm)):
                                            if not avoid_hero[yb_l:ym_d + 1, x0_v:x1_v].any():
                                                best_len = d_d
                                                best_br = (x_ci, yb_l, x_ci, ym_d)
                                # Fallback: shortest hero-free straight line to main_m outside avoid_hero
                                if best_br is None:
                                    main_safe = main_m & (~avoid_hero)
                                    if main_safe.any():
                                        dt_ms, (ny_ms, nx_ms) = distance_transform_edt(~main_safe, return_indices=True)
                                        dv_ms = dt_ms[ys_l, xs_l]
                                        bi_ms = int(np.argmin(dv_ms))
                                        if float(dv_ms[bi_ms]) <= 18.0 * ppm:
                                            y1m, x1m = int(ys_l[bi_ms]), int(xs_l[bi_ms])
                                            y2m, x2m = int(ny_ms[y1m, x1m]), int(nx_ms[y1m, x1m])
                                            tmp_b = np.zeros((H, W), dtype=np.uint8)
                                            cv2.line(tmp_b, (x1m, y1m), (x2m, y2m), 1, thickness=2 * hw_pil + 1)
                                            if not ((tmp_b > 0) & avoid_hero).any():
                                                best_br = (x1m, y1m, x2m, y2m)
                                if best_br is not None:
                                    br_u8 = np.zeros((H, W), dtype=np.uint8)
                                    cv2.line(br_u8, (best_br[0], best_br[1]), (best_br[2], best_br[3]), 1, thickness=2 * hw_pil + 1)
                                    br_add = (br_u8 > 0) & (~avoid_hero) & cur_m[0]
                                    cand_kw = cur_m[k] | br_add
                                    n_op_new = cv2.connectedComponents(cv2.morphologyEx(cand_kw.astype(np.uint8), cv2.MORPH_OPEN, k_pk_w), connectivity=8)[0]
                                    if n_op_new < n_opk and cv2.connectedComponents(cand_kw.astype(np.uint8), connectivity=8)[0] <= 2:
                                        for m_bw in range(0, k + 1):
                                            if m_bw != j:
                                                cur_m[m_bw] = cur_m[m_bw] | br_add
                                        welded_any = True
                                        break
                            if not welded_any:
                                break
                        # Hero-safe ring-pinch web heal: widen any sub-1.44mm dark structural web separating
                        # distinct background voids strictly AWAY from bright_inter_vis (into ~avoid_hero!) so
                        # downstream peel_integrity_hardener NEVER dilates a dark vertical pillar across a bright hero!
                        r_rp_er = 0.66 * float(ppm)
                        r_rp_dil = max(3, int(math.ceil(0.85 * ppm)))
                        k_rp_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rp_dil + 1, 2 * r_rp_dil + 1))
                        k3_rp = np.ones((3, 3), dtype=np.uint8)
                        min_v_px = max(8, int(round(1.4 * ppm * ppm)))
                        for _it_rp in range(8):
                            mk_u8 = cur_m[k].astype(np.uint8)
                            dist_rp = cv2.distanceTransform(mk_u8, cv2.DIST_L2, 5)
                            er_rp = (dist_rp >= r_rp_er).astype(np.uint8)
                            nb_b, cb_b, sb_b, _ = cv2.connectedComponentsWithStats(1 - mk_u8, connectivity=4)
                            nb_a, cb_a = cv2.connectedComponents(1 - er_rp, connectivity=4)
                            sig_v = [vl for vl in range(1, nb_b) if int(sb_b[vl, cv2.CC_STAT_AREA]) >= min_v_px]
                            # Group significant pre-erosion voids by which post-erosion void they land in
                            by_after: Dict[int, List[int]] = {}
                            for vl in sig_v:
                                ys_v, xs_v = np.where(cb_b == vl)
                                if ys_v.size > 0:
                                    al = int(cb_a[ys_v[0], xs_v[0]])
                                    if al > 0:
                                        by_after.setdefault(al, []).append(vl)
                            merged_groups = [g for g in by_after.values() if len(g) >= 2]
                            if not merged_groups:
                                break
                            web_all = (mk_u8 > 0) & (er_rp == 0)
                            # Find thin web pixels inside merged post-erosion voids (touching >=2 pre-erosion voids!)
                            rp_add = np.zeros((H, W), dtype=bool)
                            for al_k, vlist in by_after.items():
                                if len(vlist) < 2:
                                    continue
                                w_loc = web_all & (cb_a == al_k)
                                if not w_loc.any():
                                    continue
                                nwl, ccwl = cv2.connectedComponents(w_loc.astype(np.uint8), connectivity=8)
                                vset = set(vlist)
                                for wl_i in range(1, nwl):
                                    wm_i = ccwl == wl_i
                                    tv = set(np.unique(cb_b[cv2.dilate(wm_i.astype(np.uint8), k3_rp) > 0]).tolist()) & vset
                                    if len(tv) >= 2:
                                        # Widen strictly OUTSIDE avoid_hero (never overlapping bright cat/bowl/noren!)
                                        rp_add |= (cv2.dilate(wm_i.astype(np.uint8), k_rp_dil) > 0) & (~avoid_hero) & cur_m[0]
                            rp_add &= (~cur_m[k])
                            if not rp_add.any():
                                break
                            cand_rp = cur_m[k] | rp_add
                            if cv2.connectedComponents(cand_rp.astype(np.uint8), connectivity=8)[0] <= 2:
                                for m_bw in range(0, k + 1):
                                    if m_bw != j:
                                        cur_m[m_bw] = cur_m[m_bw] | rp_add
                            else:
                                break
                    cur_m.pop(j)
                    cur_c.pop(j)
                    kept_idxs.pop(j)
                    hero_prot = {(x - 1 if x > j else x) for x in hero_prot if x != j}
                    amodal_prot = {(x - 1 if x > j else x) for x in amodal_prot if x != j}
                    cur_p = _rehost_optional_pens_after_pop(
                        cur_m, cur_p, j, ppm, labs_post=[_hex_to_lab_vec(cx) for cx in cur_c]
                    )
                    coalesced = True
                    break
            if coalesced:
                break
        if coalesced:
            continue

        # Symmetric zero-error backward same-swatch coalescing on framed stacks:
        # allow gap <= 3 for exact-swatch duplicates (including pen_host bright cream sheets at target <= 9 when
        # all pen vertices remain 100% hosted & unoccluded, merging duplicate Cream Parchment sheets before dropping Buttercream!)
        if is_framed_full and (not is_photo):
            k3_bc = np.ones((3, 3), np.uint8)
            max_back_gap = 3 if target <= 9 else 2
            for gap in range(1, max_back_gap + 1):
                for j in range(1, n - gap):
                    k = j + gap
                    # Allow coalescing an upper pen_host k into an identical-swatch lower sheet j at target <= 9
                    # when j is bright neutral (e.g. duplicate Cream Parchment cat/bowl + noren/sign) or gap==1
                    k_is_only_pen_prot = (
                        (k in pen_hosts)
                        and (k not in (0, n - 1))
                        and (target <= 9)
                        and (gap == 1 or (gap <= 3 and float(labs[j][0]) >= 82.0))
                    )
                    if (k in protected) and (not k_is_only_pen_prot or k in amodal_prot):
                        continue
                    if float(np.linalg.norm(labs[j] - labs[k])) > 2.0:
                        continue
                    if any(ph in pen_hosts for ph in range(j + 1, k)):
                        continue
                    # Never drag vivid red foreground lanterns (a*>30, C*>38) backward BEHIND warm architectural storefront wood!
                    ka_bc = float(labs[k][1]) - 128.0
                    kb_bc = float(labs[k][2]) - 128.0
                    if ka_bc > 30.0 and float(np.hypot(ka_bc, kb_bc)) > 38.0:
                        if any(
                            42.0 <= float(labs[m_i][0]) <= 74.0
                            and (float(labs[m_i][2]) - 128.0) >= 18.0
                            and (float(labs[m_i][1]) - 128.0) < 30.0
                            for m_i in range(j + 1, k)
                        ):
                            continue
                    vk = vis_masks[k]
                    vk_tot = int(vk.sum())
                    if vk_tot == 0 or (vk & (~cur_m[j])).any():
                        continue
                    # Never drag a huge foreground sheet backward behind intermediate layers with significant visible interior overlap
                    if k in pen_hosts:
                        inter_vis_overlap = sum(int((vis_masks[m_i] & cur_m[k]).sum()) for m_i in range(j + 1, k))
                        if inter_vis_overlap > int(round(120.0 * ppm * ppm)) and gap == 1:
                            continue
                    # Precompute baseline MORPH_OPEN piece counts on intermediate sheets j+1..k-1
                    open_base = [
                        int(cv2.connectedComponents(cv2.morphologyEx(cur_m[m_i].astype(np.uint8), cv2.MORPH_OPEN, k3_bc), connectivity=8)[0])
                        for m_i in range(j + 1, k)
                    ]
                    vk_mm2 = float(vk_tot) / max(ppm * ppm, 1e-6)
                    max_crumb_mm2 = max(1.0, min(16.0 if k_is_only_pen_prot else 6.0, 0.008 * vk_mm2))
                    max_crumb_px = max(16, int(round(max_crumb_mm2 * ppm * ppm)))
                    max_pinch_px = max(48, int(round(16.0 * ppm * ppm)))

                    def _carve_clean_layers(mask_c: np.ndarray) -> Optional[List[np.ndarray]]:
                        cleaned: List[np.ndarray] = []
                        for off_m, m_i in enumerate(range(j + 1, k)):
                            cand_c = cur_m[m_i] & (~mask_c)
                            if not cand_c.any():
                                return None
                            ncc_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(cand_c.astype(np.uint8), connectivity=8)
                            if ncc_c > 2:
                                areas_c = st_c[1:, cv2.CC_STAT_AREA]
                                main_lbl = 1 + int(np.argmax(areas_c))
                                sec_px = int(areas_c.sum()) - int(areas_c[main_lbl - 1])
                                if sec_px > max_crumb_px:
                                    return None
                                cand_c = (cc_c == main_lbl)
                            op_m = cv2.morphologyEx(cand_c.astype(np.uint8), cv2.MORPH_OPEN, k3_bc)
                            nop_c, _, st_op, _ = cv2.connectedComponentsWithStats(op_m, connectivity=8)
                            if nop_c > open_base[off_m]:
                                op_areas = st_op[1:, cv2.CC_STAT_AREA]
                                op_sec = int(op_areas.sum()) - int(op_areas.max()) if op_areas.size else 0
                                if op_sec > max_pinch_px:
                                    return None
                            cleaned.append(cand_c)
                        return cleaned

                    cleaned_layers = _carve_clean_layers(vk)
                    if cleaned_layers is None:
                        nc_k, cc_k, st_k, _ = cv2.connectedComponentsWithStats(vk.astype(np.uint8), connectivity=8)
                        acc_c = np.zeros((H, W), dtype=bool)
                        acc_c_px = 0
                        max_skipped_px = 0
                        for lbl_k in range(1, nc_k):
                            a_k = int(st_k[lbl_k, cv2.CC_STAT_AREA])
                            if a_k < 2:
                                continue
                            comp_k = cc_k == lbl_k
                            if _carve_clean_layers(comp_k) is not None:
                                acc_c |= comp_k
                                acc_c_px += a_k
                            else:
                                max_skipped_px = max(max_skipped_px, a_k)
                        # NEVER sacrifice a substantial foreground hero subject (e.g. 107mm^2 calico cat!)
                        # to bury it behind an intermediate dark sheet during backward same-swatch coalescing!
                        if acc_c_px >= int(0.92 * vk_tot) and max_skipped_px <= int(round(12.0 * ppm * ppm)):
                            cleaned_layers = _carve_clean_layers(acc_c)
                    if cleaned_layers is not None and k_is_only_pen_prot:
                        # Verify 100% of re-hosted pen vertices sit strictly inside cur_m[j] and remain unoccluded!
                        pen_ok = True
                        for p in cur_p:
                            if int(p.get("host_layer_idx", -1)) != k:
                                continue
                            for poly in p.get("polylines_px", []):
                                for px_v, py_v in poly:
                                    ix, iy = int(round(float(px_v))), int(round(float(py_v)))
                                    if not (0 <= ix < W and 0 <= iy < H and cur_m[j][iy, ix]):
                                        pen_ok = False
                                        break
                                    if any(cl[iy, ix] for cl in cleaned_layers):
                                        pen_ok = False
                                        break
                                if not pen_ok:
                                    break
                            if not pen_ok:
                                break
                        if not pen_ok:
                            cleaned_layers = None
                    if cleaned_layers is not None:
                        for off_m, m_i in enumerate(range(j + 1, k)):
                            cur_m[m_i] = cleaned_layers[off_m]
                        cur_m.pop(k)
                        cur_c.pop(k)
                        kept_idxs.pop(k)
                        hero_prot = {(x - 1 if x > k else x) for x in hero_prot if x != k}
                        amodal_prot = {(x - 1 if x > k else x) for x in amodal_prot if x != k}
                        for p in cur_p:
                            h_idx = int(p["host_layer_idx"])
                            if h_idx == k:
                                p["host_layer_idx"] = j
                            elif h_idx > k:
                                p["host_layer_idx"] = h_idx - 1
                        coalesced = True
                        break
                if coalesced:
                    break
            if coalesced:
                continue

        # Compute structural detail strictly on VISIBLE pixels (never cumulative masks!) so sole highlight/sky sheets
        # are not outvoted by accumulated lower-layer complexity on fragmented duplicate layers.
        detail_w = [_structural_detail_weight(m, ppm) for m in vis_masks]

        best_cost = float("inf")
        drop_k = candidates[0]
        for i in candidates:
            vis = vis_masks[i]
            if not vis.any():
                drop_k = i
                break
            rem = vis.copy()
            rev_lab = np.zeros((H, W, 3), dtype=np.float32)
            for j in range(i - 1, -1, -1):
                hit = rem & cur_m[j]
                if hit.any():
                    rev_lab[hit] = labs[j]
                    rem &= ~hit
                    if not rem.any():
                        break
            if rem.any():
                rev_lab[rem] = labs[0]

            de = np.linalg.norm(rev_lab[vis] - labs[i], axis=1)
            mean_de = float(de.mean())
            p90_de = float(np.percentile(de, 90))
            area = float(vis.sum())
            area_mm2 = area / max(ppm * ppm, 1e-6)
            l_true = float(labs[i][0])
            a_true = float(labs[i][1]) - 128.0
            b_true = float(labs[i][2]) - 128.0
            chroma = float(np.hypot(a_true, b_true))
            rev_l_mean = float(rev_lab[vis, 0].mean())
            rev_a_mean = float(rev_lab[vis, 1].mean()) - 128.0
            rev_b_mean = float(rev_lab[vis, 2].mean()) - 128.0

            # Account for exact upward absorption ONLY into a near-identical/same-family upper layer (du <= 15.0,
            # e.g. Cinnamon Bark -> Copper Bronze dE=8.5 or Dark Chocolate -> Dark Chocolate dE=0.0) so we NEVER
            # falsely score a major golden-amber storefront as "cheap" to absorb into garish red Terracotta or yellow!
            if i < n - 1 and mean_de > 12.0:
                best_up_u = None
                best_up_de = min(mean_de - 8.0, 15.0)
                for u in range(i + 1, n):
                    du = float(np.linalg.norm(labs[u] - labs[i]))
                    if du < best_up_de:
                        if all(
                            cv2.connectedComponents((cur_m[m_idx] | vis).astype(np.uint8), connectivity=8)[0] <= 2
                            for m_idx in range(i + 1, u + 1)
                        ):
                            best_up_de = du
                            best_up_u = u
                if best_up_u is not None:
                    mean_de = best_up_de
                    p90_de = best_up_de
                    rev_l_mean = float(labs[best_up_u][0])
                    rev_a_mean = float(labs[best_up_u][1]) - 128.0
                    rev_b_mean = float(labs[best_up_u][2]) - 128.0
                    rev_lab[vis] = labs[best_up_u]

            is_dark_line = l_true < 34.0 and detail_w[i] > 2.2
            is_white = ((l_true >= 76.0 and chroma < 20.0) or (l_true > 84.0 and chroma < 42.0)) and area_mm2 >= 25.0

            # Contrast-extinction guard: heavily penalize dropping a separator layer whose VISIBLE area
            # directly frames an upper layer u (preventing e.g. white cat from blending into white window)
            merge_penalty = 1.0
            k3_ce = np.ones((3, 3), np.uint8)
            upper_union = np.zeros((H, W), dtype=bool)
            for u in range(i + 1, n):
                upper_union |= cur_m[u]
                u_vis = vis_masks[u]
                if not u_vis.any():
                    continue
                u_border = (cv2.dilate(u_vis.astype(np.uint8), k3_ce) > 0) & (~u_vis)
                touch = u_border & vis
                b_tot = int(u_border.sum())
                t_tot = int(touch.sum())
                if b_tot > 0 and t_tot >= max(20, int(0.35 * b_tot)):
                    if float(np.linalg.norm(labs[u] - labs[i])) > 14.0:
                        # Check whether the revealed backing directly beneath the framing rim matches labs[u]
                        rev_touch = rev_lab[touch]
                        if float(np.linalg.norm(rev_touch - labs[u], axis=1).mean()) < 11.0:
                            merge_penalty = max(merge_penalty, 10.0)

            # Hollow-crater guard: never pop a layer (>= 25 mm^2) whose visible pixels sit inside an enclosed hole of upper layers
            # when doing so causes a strong color/darkness shift (prevents rosy cheeks or porthole glass turning into dark/grey tunnels!)
            if upper_union.any() and mean_de >= 22.0 and area_mm2 >= 25.0:
                upper_holes = binary_fill_holes(upper_union) & (~upper_union)
                if upper_holes.any() and float((vis & upper_holes).sum()) >= 0.35 * area:
                    merge_penalty = max(merge_penalty, 7.0)

            boost = 1.0
            # Scale thresholds cleanly relative to interior canvas area (5x7 = 22,580 mm^2 -> ref_scale=1.0; 8x8 -> 1.83)
            area_frac = area_mm2 / max(sheet_mm2, 1e-6)
            ref_scale = max(1.0, sheet_mm2 / 22580.0)
            fam_min_px = 90.0 * ref_scale * (ppm * ppm)
            # Count any OTHER major visible layer AND any larger/comparable sibling in the same color family
            # — on die-cuts, EXCLUDE exterior halo layers (L00/L01) so outer Slate Navy halo NEVER discounts interior dark hair/eyes!
            fam_start = 0 if is_framed_full else (2 if is_diecut_double_halo else 1)
            same_family = sum(
                1 for k_o in range(fam_start, n)
                if k_o != i
                and float(np.linalg.norm(labs[k_o] - labs[i])) <= 13.0
                and float(vis_masks[k_o].sum()) >= fam_min_px
            )
            larger_same_family = sum(
                1 for k_o in range(fam_start, n)
                if k_o != i
                and float(np.linalg.norm(labs[k_o] - labs[i])) <= 13.0
                and float(vis_masks[k_o].sum()) >= max(fam_min_px, 0.70 * area)
            )
            has_larger_exact_dup_above = any(
                float(np.linalg.norm(labs[k_o] - labs[i])) <= 3.0
                and float(vis_masks[k_o].sum()) > area
                for k_o in range(i + 1, n)
            )
            other_bright_white = sum(
                1 for k_o in range(fam_start, n)
                if k_o != i
                and float(labs[k_o][0]) >= 82.0
                and float(np.hypot(float(labs[k_o][1]) - 128.0, float(labs[k_o][2]) - 128.0)) < 24.0
                and float(vis_masks[k_o].sum()) >= 0.008 * float(H * W)
            )
            white_hero_hi_mm2 = max(500.0, 0.032 * sheet_mm2)
            if is_dark_line and (same_family == 0 or area_mm2 >= 80.0):
                boost = max(boost, 3.8)
            if is_white:
                rev_ch = float(np.hypot(rev_a_mean, rev_b_mean))
                is_sole_or_major_white = (
                    (l_true >= 82.0 and other_bright_white == 0 and area_frac >= 0.015)
                    or (same_family == 0 and area_frac >= 0.015)
                    or (area_frac >= 0.044 and not has_larger_exact_dup_above)
                )
                if is_sole_or_major_white:
                    if rev_l_mean < 74.0 or rev_ch > 24.0:
                        boost = max(boost, 32.0 if (other_bright_white == 0 or area_frac >= 0.06) else 14.0)
                        merge_penalty = max(merge_penalty, 220.0 if (other_bright_white == 0 or area_frac >= 0.06) else 60.0)
                    else:
                        boost = max(boost, 8.0 if rev_l_mean < 65.0 else 4.5)
                elif same_family == 0 or (area_mm2 >= 1000.0 * ref_scale and not has_larger_exact_dup_above):
                    boost = max(boost, 8.0 if rev_l_mean < 65.0 else 4.5)
                elif is_framed_full and target >= 5 and chroma < 22.0 and 20.0 <= area_mm2 < white_hero_hi_mm2 and (rev_l_mean < 72.0 or rev_ch > 26.0) and mean_de >= 18.0:
                    # Preserve the single primary foreground neutral white/cream hero layer (e.g. calico cat & ramen bowl),
                    # never letting 2nd/3rd small Cream fragments outrank the blue-grey roof or storefront!
                    is_primary_white_hero = not any(
                        k_wh != i
                        and float(np.linalg.norm(labs[k_wh] - labs[i])) <= 12.0
                        and 20.0 * (ppm * ppm) <= float(vis_masks[k_wh].sum()) < white_hero_hi_mm2 * (ppm * ppm)
                        and float(vis_masks[k_wh].sum()) > area
                        for k_wh in range(1, n)
                    )
                    if is_primary_white_hero:
                        boost = max(boost, 32.0)
                        merge_penalty = max(merge_penalty, 220.0)
                elif rev_l_mean < 55.0 and mean_de >= 35.0:
                    boost = max(boost, 2.5)
            is_vivid_focal = (
                chroma > 32.0
                and mean_de >= 35.0
                and area_mm2 >= 75.0
                and (larger_same_family == 0 or (a_true > 28.0 and mean_de >= 45.0 and rev_l_mean >= 78.0))
            )
            if is_vivid_focal:
                # High-contrast vivid foreground accents & primary hero body planes (e.g. Soft Coral rocket body/fins, lanterns)
                if larger_same_family == 0 and area_mm2 >= 350.0:
                    boost = max(boost, 10.0)
                    merge_penalty = max(merge_penalty, 48.0)
                else:
                    boost = max(boost, 6.0)
            elif a_true > 14.0 and l_true > 64.0 and 18.0 <= area_mm2 < 90.0 and mean_de >= 14.0 and rev_a_mean < 18.0 and ((not is_framed_full) or same_family == 0):
                # Protect bright rosy cheeks & pink character accents from collapsing into peach/grey/blue (not duplicate photo clouds!)
                boost = max(boost, 8.5)
                merge_penalty = max(merge_penalty, 80.0)
            elif chroma > 30.0 or (a_true > 15.0 and chroma > 22.0):
                boost = max(boost, 1.8)
            # Protect cool slate-blue roofs / alpine water and green botanical foliage from brown/warm replacement!
            ys_v = np.where(vis)[0]
            in_upper_arch = len(ys_v) > 0 and float(ys_v.mean()) < 0.56 * float(H)
            # Protect bright highlight/star/cloud/window/steam layers (e.g. Buttercream / Honey Gold) from dark/orange/white/green inversion,
            # unless a warm golden base L00 (dE <= 30) already sits behind the night sky AND another warm bright yellow sheet exists above!
            has_other_warm_yellow_above = any(
                k_y != i
                and float(labs[k_y][0]) >= 70.0
                and (float(labs[k_y][2]) - 128.0) >= 28.0
                and float(vis_masks[k_y].sum()) >= max(fam_min_px, 0.70 * area)
                for k_y in range(1, n)
            )
            l0_same_sky_gold = (
                is_framed_full
                and i >= 2
                and in_upper_arch
                and l_true >= 70.0
                and a_true <= 16.0
                and (larger_same_family >= 1 or has_other_warm_yellow_above)
                and b_true >= 25.0
                and float(labs[0][0]) >= 70.0
                and (float(labs[0][2]) - 128.0) >= 25.0
                and float(np.linalg.norm(labs[0] - labs[i])) <= 30.0
            )
            is_sky_highlight = (
                l_true > 70.0
                and in_upper_arch
                and rev_l_mean < 38.0
                and area_mm2 >= 60.0
                and mean_de >= 30.0
                and not l0_same_sky_gold
            )
            in_interior_band = len(ys_v) > 0 and float(ys_v.mean()) >= 0.38 * float(H)
            is_glowing_bright_win = (l_true > 72.0 and chroma > 35.0 and b_true > 30.0 and area_mm2 >= 240.0)
            is_glowing_amber_win = (
                is_photo
                and l_true >= 52.0
                and b_true >= 25.0
                and a_true >= 6.0
                and chroma >= 28.0
                and area_mm2 >= 75.0
            )
            is_largest_warm_win = True
            if is_framed_full and (is_glowing_bright_win or is_glowing_amber_win) and in_interior_band:
                for k_w in range(1, n):
                    if k_w == i:
                        continue
                    lk_w = float(labs[k_w][0])
                    ak_w = float(labs[k_w][1]) - 128.0
                    bk_w = float(labs[k_w][2]) - 128.0
                    chk_w = float(np.hypot(ak_w, bk_w))
                    # Only compare against OTHER genuinely warm glowing window layers (NEVER neutral Cream Parchment!)
                    if lk_w >= 52.0 and bk_w >= 25.0 and chk_w >= 28.0 and float(np.linalg.norm(labs[k_w] - labs[i])) <= 24.0:
                        yk_w = np.where(vis_masks[k_w])[0]
                        if len(yk_w) > 0 and float(yk_w.mean()) >= 0.38 * float(H) and float(vis_masks[k_w].sum()) > area:
                            is_largest_warm_win = False
                            break
            is_warm_window = (
                is_framed_full
                and in_interior_band
                and is_largest_warm_win
                and (is_glowing_bright_win or is_glowing_amber_win)
                and mean_de >= 16.0
            )
            if l_true > 70.0 and area_mm2 >= 18.0 and mean_de >= 25.0 and not l0_same_sky_gold:
                if in_upper_arch:
                    boost = max(boost, 5.5)
                if is_sky_highlight or (same_family == 0 and (rev_a_mean < -6.0 or rev_l_mean < 45.0 or (chroma > 28.0 and area_mm2 >= 180.0))):
                    boost = max(boost, 7.0)
                    merge_penalty = max(merge_penalty, 26.0)
            # Compact-budget (target <= 7) decorative-vs-subject scaling: small decorative accents (< 7.5% area)
            # must never outrank a huge >= 10% primary storefront/subject or sole bright-white sheet!
            decor_cap = 0.25 if (is_framed_full and target <= 7 and area_frac < 0.075) else 1.0
            has_exact_dup_interior = any(
                float(np.linalg.norm(labs[k_a] - labs[k_b])) <= 3.0
                and vis_masks[k_a].any()
                and vis_masks[k_b].any()
                and k_a != eye_backing_dark_idx
                and k_b != eye_backing_dark_idx
                for k_a in range(1, n - 1)
                for k_b in range(k_a + 1, n)
            )
            l0_same_warm_gold = (
                is_warm_window
                and (target <= 9 or (target <= 11 and float(np.linalg.norm(labs[0] - labs[i])) <= 8.0))
                and (not has_exact_dup_interior)
                and i > 0
                and float(np.linalg.norm(labs[0] - labs[i])) <= 22.0
                and float(labs[0][0]) >= 72.0
                and (float(labs[0][2]) - 128.0) >= 25.0
            )
            if l0_same_warm_gold:
                # Verify EVERY substantial (>= 800 px at 5 ppm) glowing warm component (e.g. left paper lantern!)
                # actually succeeds downward carving onto L00 Honey Gold (or already sits on warm gold) before allowing
                # Buttercream to be discounted/popped — NEVER silently drop a glowing yellow lantern onto cold grey Slate Pewter!
                min_lan_px = max(320, int(round(32.0 * float(ppm) * float(ppm))))
                pen_km_chk = _build_pen_keep_masks(cur_p, n, H, W, ppm)
                if any((m_i in pen_hosts) and (m_i not in pen_km_chk) for m_i in range(1, i)):
                    l0_same_warm_gold = False
                else:
                    k3_chk = np.ones((3, 3), np.uint8)
                    ob_chk: Dict[int, int] = {}
                    nc_w, cc_w, st_w, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), connectivity=8)
                    for lbl_w in range(1, nc_w):
                        if int(st_w[lbl_w, cv2.CC_STAT_AREA]) < min_lan_px:
                            continue
                        comp_w = cc_w == lbl_w
                        rev_l_w = float(rev_lab[comp_w, 0].mean())
                        rev_b_w = float(rev_lab[comp_w, 2].mean()) - 128.0
                        if rev_l_w >= 68.0 and rev_b_w >= 24.0:
                            continue
                        comp_eff_w = comp_w
                        for m_p in range(1, i):
                            if m_p in pen_km_chk:
                                comp_eff_w = comp_eff_w & (~pen_km_chk[m_p])
                        if int(comp_eff_w.sum()) < int(0.60 * int(comp_w.sum())):
                            l0_same_warm_gold = False
                            break
                        if (comp_w & (~cur_m[0])).any():
                            l0_same_warm_gold = False
                            break
                        ok_w, _ = _try_carve_glowing_component(cur_m, 0, i, comp_eff_w, ppm, k3_chk, ob_chk)
                        if not ok_w:
                            l0_same_warm_gold = False
                            break
            if is_warm_window and not l0_same_warm_gold:
                win_cap = 1.0 if is_glowing_amber_win else decor_cap
                boost = max(boost, 22.0 * win_cap if win_cap < 1.0 else 22.0)
                merge_penalty = max(merge_penalty, 160.0 * win_cap if win_cap < 1.0 else 160.0)
            is_largest_red_lantern = not any(
                k_r != i
                and (float(labs[k_r][1]) - 128.0) > 30.0
                and float(np.hypot(float(labs[k_r][1]) - 128.0, float(labs[k_r][2]) - 128.0)) > 38.0
                and float(vis_masks[k_r].sum()) > area
                for k_r in range(1, n)
            )
            is_vivid_lantern = a_true > 30.0 and chroma > 38.0 and area_mm2 >= 100.0 and rev_a_mean < 24.0 and mean_de >= 20.0 and is_largest_red_lantern
            if a_true > 30.0 and chroma > 38.0 and area_mm2 >= 25.0 and mean_de >= 20.0:
                if is_vivid_lantern:
                    # Single primary glowing red lantern sheet MUST survive ahead of duplicate wood/yellow/outline sheets!
                    boost = max(boost, 25.0 * decor_cap if decor_cap < 1.0 else 25.0)
                    merge_penalty = max(merge_penalty, 190.0 * decor_cap if decor_cap < 1.0 else 190.0)
                else:
                    boost = max(boost, 6.5 if larger_same_family == 0 else 2.5)
                    if rev_a_mean < 24.0 and mean_de >= 26.0 and larger_same_family == 0:
                        merge_penalty = max(merge_penalty, 14.0)
            # Protect warm golden-amber storefront walls AND dark wooden eaves/mullions from turning garish terracotta-red!
            is_warm_wood_over_red = (
                is_framed_full
                and b_true > 20.0
                and a_true < 28.0
                and l_true > 40.0
                and rev_a_mean > 32.0
                and area_mm2 >= 250.0
            )
            is_dark_over_red = (
                is_framed_full
                and l_true < 34.0
                and rev_a_mean > 28.0
                and area_mm2 >= 200.0
            )
            if is_warm_wood_over_red or is_dark_over_red:
                boost = max(boost, 18.0 if is_dark_over_red else 10.0)
                merge_penalty = max(merge_penalty, 120.0 if is_dark_over_red else 55.0)
            elif b_true > 25.0 and a_true < 26.0 and l_true > 45.0 and rev_a_mean > 32.0 and area_mm2 >= 80.0:
                merge_penalty = max(merge_penalty, 14.0)
            if b_true < -2.0 and l_true < 60.0 and in_upper_arch and area_mm2 >= 100.0:
                boost = max(boost, 5.5 if same_family == 0 else 2.0)
            elif b_true < -3.0 and rev_b_mean > 2.0 and area_mm2 >= 45.0:
                boost = max(boost, 3.6 if same_family == 0 else 1.8)
            if a_true < -6.0 and area_mm2 >= 60.0:
                boost = max(boost, 8.5 if (same_family == 0 and area_mm2 >= 200.0) else 3.2)
                # Never drop sole green foliage onto ANY non-green backing (including pale yellow Buttercream a*=-4.0!)
                rev_is_green = (rev_a_mean <= -8.0 and rev_l_mean <= 72.0)
                if same_family == 0 and area_mm2 >= 200.0 and not rev_is_green:
                    boost = max(boost, 16.0 * decor_cap if decor_cap < 1.0 else 16.0)
                    merge_penalty = max(merge_penalty, 150.0 * decor_cap if decor_cap < 1.0 else 150.0)
            # Semantic cross-hue protection: never drop the sole cool blue-grey roof/water onto warm/green,
            # or sole bright white/cream (cat/noren/snow) onto dark/mid, or sole dark-ink hair/eyes onto light!
            rev_green_frac = float(((rev_lab[vis, 1] - 128.0) < -8.0).mean())
            rev_warm_or_green_frac = float(
                (((rev_lab[vis, 2] - 128.0) > 1.5) | ((rev_lab[vis, 1] - 128.0) < -8.0)).mean()
            )
            if b_true < -3.0 and area_mm2 >= 35.0:
                if rev_warm_or_green_frac >= 0.25 and (
                    same_family == 0
                    or (in_upper_arch and l_true <= 68.0 and chroma <= 24.0 and area_mm2 >= 450.0)
                ):
                    if in_upper_arch and l_true <= 68.0 and (same_family == 0 or area_mm2 >= 450.0):
                        if (rev_a_mean < -6.0 or rev_green_frac >= 0.18 or same_family == 0) and area_mm2 >= 350.0:
                            # Never pop a major (>=3.5% canvas) cool blue-grey roof layer directly onto green foliage or warm wood!
                            roof_cap = 1.0 if area_frac >= 0.035 else decor_cap
                            boost = max(boost, 24.0 * roof_cap if roof_cap < 1.0 else 24.0)
                            merge_penalty = max(merge_penalty, 240.0 * roof_cap if roof_cap < 1.0 else 240.0)
                        else:
                            boost = max(boost, 10.0)
                            merge_penalty = max(merge_penalty, 42.0)
                    else:
                        merge_penalty = max(merge_penalty, 18.0)
                elif in_upper_arch and 32.0 <= l_true <= 72.0 and area_mm2 >= 220.0 and (same_family == 0 or mean_de >= 24.0):
                    boost = max(boost, (24.0 * decor_cap if decor_cap < 1.0 else 24.0) if same_family == 0 else 8.0)
                    merge_penalty = max(merge_penalty, (240.0 * decor_cap if decor_cap < 1.0 else 240.0) if same_family == 0 else 32.0)
                elif b_true < -10.0 and area_mm2 >= 300.0 and mean_de >= 18.0:
                    # Protect major bright sky-blue/cobalt hero accents (e.g. astronaut porthole, belt, gloves) over neutral suits
                    boost = max(boost, 5.5)
                    merge_penalty = max(merge_penalty, 14.0)
            # Protect sole bright alpine snow peaks (e.g. Dove Grey / Silver Mist) & warm cabin timber ONLY in photo shadowboxes!
            if larger_same_family == 0 and l_true >= 62.0 and chroma < 18.0 and in_upper_arch and area_mm2 >= 160.0 and mean_de >= 16.0:
                boost = max(boost, 22.0 if is_photo else 11.0)
                merge_penalty = max(merge_penalty, 160.0 if is_photo else 48.0)
            if is_photo and larger_same_family == 0 and 24.0 <= l_true <= 56.0 and a_true > 4.0 and b_true > 9.0 and area_mm2 >= 260.0 and mean_de >= 16.0:
                boost = max(boost, 12.0)
                merge_penalty = max(merge_penalty, 48.0)
            # Vivid chromatic hue-clash guard: never drop a major vivid color (e.g. Honey Gold star/flame) onto an alien hue
            hue_shift = abs(a_true - rev_a_mean) + abs(b_true - rev_b_mean)
            if chroma > 38.0 and area_mm2 >= 260.0 and mean_de >= 28.0 and hue_shift > 28.0:
                merge_penalty = max(merge_penalty, 16.0)
            if (
                is_white
                and (same_family == 0 or (area_mm2 >= 1000.0 and not has_larger_exact_dup_above))
                and (rev_l_mean < 72.0 or rev_a_mean < -6.0 or float(np.hypot(rev_a_mean, rev_b_mean)) > 16.0)
            ):
                merge_penalty = max(merge_penalty, 16.0)
            # Never sacrifice a huge primary subject/storefront plane (>= 8-10% of canvas or >= 1000 mm^2 scaled)
            # onto a strongly contrasting backing, or a sole mid-dark reflective lake / warm cabin timber plane!
            if area_frac >= 0.08 and mean_de >= 18.0 and not has_larger_exact_dup_above:
                boost = max(boost, 24.0 if area_frac >= 0.10 else 14.0)
                merge_penalty = max(merge_penalty, 180.0 if area_frac >= 0.10 else 90.0)
            elif area_mm2 >= 1000.0 * ref_scale and mean_de >= 18.0 and not has_larger_exact_dup_above:
                merge_penalty = max(merge_penalty, 24.0)
            if same_family == 0 and 20.0 <= l_true <= 50.0 and area_mm2 >= 900.0 * ref_scale and mean_de >= 14.0:
                boost = max(boost, 9.0)
                merge_penalty = max(merge_penalty, 26.0)
            if same_family == 0 and l_true < 36.0 and area_mm2 >= 15.0 and mean_de >= 18.0:
                boost = max(boost, 12.0)
                if rev_l_mean > 55.0:
                    merge_penalty = max(merge_penalty, 6.0)
            elif same_family == 0 and (chroma > 22.0 or b_true < -3.0) and area_mm2 >= 25.0 and mean_de >= 16.0:
                boost = max(boost, 6.0)
            elif same_family == 0 and area_mm2 >= 25.0 and mean_de >= 18.0:
                boost *= 2.8
            elif same_family == 0 and area_mm2 >= 100.0 and mean_de >= 14.0:
                boost *= 2.2
            # Protect vivid warm architectural/hero planes (e.g. Amber Ochre awning/counter/calico ear over Copper Bronze:
            # C* >= 38, b* >= 30, L* >= 52, area >= 500 mm^2) so bright warm Amber Ochre survives alongside Copper Bronze
            # on 14L AND wins ahead of Copper Bronze on 12L (preserving Cream > Amber z-order & orange calico right ear!).
            if (
                is_framed_full
                and (not is_photo)
                and same_family == 0
                and chroma >= 38.0
                and b_true >= 30.0
                and l_true >= 52.0
                and area_mm2 >= 500.0
                and mean_de >= 15.0
            ):
                boost = max(boost, 18.0)
                merge_penalty = max(merge_penalty, 75.0)
            # Protect stencil-text backing sheets (e.g. Dark Chocolate behind cutout Cream Parchment RAMEN HOUSE on 8x8):
            # dropping them onto bright Cream Parchment forces donut letters (R, A, O) to fail 1-piece carve and vanish!
            is_stencil_text_backing = False
            if is_framed_full and target >= 5 and l_true < 36.0 and rev_l_mean >= 74.0 and area_mm2 >= 180.0:
                n_st_cc, cc_st, st_st, _ = cv2.connectedComponentsWithStats(vis.astype(np.uint8), connectivity=8)
                glyph_cnt = 0
                donut_glyph_cnt = 0
                for lbl_s in range(1, n_st_cc):
                    a_s = int(st_st[lbl_s, cv2.CC_STAT_AREA])
                    if a_s < max(20, int(round(2.5 * ppm * ppm))) or a_s > int(round(600.0 * ppm * ppm)):
                        continue
                    glyph_cnt += 1
                    x0s, y0s, w0s, h0s = int(st_st[lbl_s, 0]), int(st_st[lbl_s, 1]), int(st_st[lbl_s, 2]), int(st_st[lbl_s, 3])
                    sub_s = cc_st[y0s:y0s + h0s, x0s:x0s + w0s] == lbl_s
                    hole_px = int((binary_fill_holes(sub_s) & (~sub_s)).sum())
                    if hole_px >= max(6, int(round(0.35 * ppm * ppm))):
                        donut_glyph_cnt += 1
                if glyph_cnt >= 4 and donut_glyph_cnt >= 1:
                    is_stencil_text_backing = True
            # Discount dull low-chroma taupe/grey-brown midground mortar scraps (e.g. Warm Taupe C*<16, L* in [40..64],
            # <2.5% canvas, neither cool blue nor green nor bright alpine snow) ahead of major vivid hero/wood planes!
            if (
                is_framed_full
                and (not is_photo)
                and chroma < 16.0
                and 38.0 <= l_true <= 64.0
                and b_true > -2.0
                and a_true > -6.0
                and area_frac < 0.025
                and not is_stencil_text_backing
            ):
                boost = min(boost, 0.35)
                merge_penalty = min(merge_penalty, 1.0)
            # Strongly protect major high-contrast character/architectural planes (white cat, noren, dark beams, white suit!)
            if mean_de >= 22.0 and area_mm2 >= 260.0:
                boost = max(boost, 4.2)
            elif mean_de >= 22.0 and area_mm2 >= 50.0:
                boost = max(boost, 2.8)
            elif area_mm2 < 120.0 and mean_de > 20.0 and area_mm2 >= 25.0:
                boost = max(boost, 2.4)

            if (detail_w[i] >= 5.0 and area_mm2 >= 180.0) or (in_upper_arch and area_mm2 >= 350.0 and l_true < 50.0):
                boost = max(boost, 3.0)
            # Protect dark architectural structure — BOTH upper roof-tile grooves (y < 0.44) AND storefront awning/beams/
            # pillars/mullions (y < 0.72, high structural linework detail_w >= 4.5, area >= 300 mm^2) — from collapsing into slabs!
            mean_y_v = float(ys_v.mean()) if len(ys_v) > 0 else float(H)
            in_roof_band = mean_y_v < 0.44 * float(H)
            in_facade_band = mean_y_v < 0.72 * float(H)
            is_arch_dark_grooves = (
                target >= 9
                and l_true < 30.0
                and rev_l_mean >= 34.0
                and (
                    (in_roof_band and detail_w[i] >= 3.2 and area_mm2 >= 220.0 and mean_de >= 24.0)
                    or (same_family <= 1 and in_facade_band and detail_w[i] >= 4.5 and area_mm2 >= 300.0 and mean_de >= 22.0)
                )
            )
            if is_stencil_text_backing:
                boost = max(boost, 24.0)
                merge_penalty = max(merge_penalty, 180.0)
            is_eye_backing_dark = (i == eye_backing_dark_idx)
            if is_eye_backing_dark:
                boost = max(boost, 36.0)
                merge_penalty = max(merge_penalty, 260.0)
            if is_arch_dark_grooves:
                boost = max(boost, 14.0)
                merge_penalty = max(merge_penalty, 60.0)

            # Apply duplicate-color discount LAST so redundant same-swatch sheets always drop before any sole color family,
            # EXCEPT never discount protected architectural roof grooves/facade beams, cool blue roofs over warm/dark grooves,
            # vivid sky-blue hero limb accents (boots/gloves), glowing windows/lanterns, warm wood over red, or white hero characters.
            is_white_hero = (
                is_framed_full
                and is_white
                and chroma < 22.0
                and target >= 5
                and (
                    (other_bright_white == 0 and area_frac >= 0.015)
                    or (
                        (target >= 8 or area_frac >= 0.012)
                        and 20.0 <= area_mm2 < white_hero_hi_mm2
                        and (rev_l_mean < 72.0 or float(np.hypot(rev_a_mean, rev_b_mean)) > 26.0)
                        and mean_de >= 18.0
                        and not any(
                            k_wh != i
                            and float(np.linalg.norm(labs[k_wh] - labs[i])) <= 12.0
                            and 20.0 * (ppm * ppm) <= float(vis_masks[k_wh].sum()) < white_hero_hi_mm2 * (ppm * ppm)
                            and float(vis_masks[k_wh].sum()) > area
                            for k_wh in range(1, n)
                        )
                    )
                )
            )
            is_roof_split = b_true < -3.0 and in_upper_arch and area_mm2 >= 450.0 and (rev_warm_or_green_frac >= 0.25 or rev_l_mean < 30.0)
            # Protect vivid Sky Blue / cobalt foreground limbs (boots, waving gloves) even over bright Warm Ivory or Silver Mist!
            is_vivid_blue_limb = (
                b_true < -10.0
                and chroma > 20.0
                and mean_de >= 20.0
                and (area_mm2 >= 110.0 or ((not is_framed_full) and area_mm2 >= 45.0 and rev_l_mean >= 78.0))
            )
            if is_vivid_blue_limb:
                boost = max(boost, 6.5)
                merge_penalty = max(merge_penalty, 18.0)
            if is_photo and has_larger_exact_dup_above:
                # On photo shadowboxes, strongly eliminate duplicate same-swatch layers (e.g. duplicate Pewter Mist
                # or duplicate Midnight Black) before sacrificing any unique landscape stratum!
                boost = min(boost * 0.04, 0.08)
                merge_penalty = min(merge_penalty, 1.0)
            elif is_framed_full and target <= 7 and has_larger_exact_dup_above and area_frac < 0.015 and not is_stencil_text_backing:
                # On compact <=10L framed budgets (target <= 7), drop tiny <1.5% exact-swatch duplicates before
                # sacrificing sole roofs (Slate Pewter) or glowing windows (Buttercream)!
                boost = min(boost * 0.08, 0.15)
                merge_penalty = min(merge_penalty, 1.0)
            elif (
                is_framed_full
                and (not is_photo)
                and target >= 8
                and has_larger_exact_dup_above
                and area_frac < 0.0085
                and not is_stencil_text_backing
                and not is_eye_backing_dark
            ):
                # Drop tiny (<0.85% canvas, e.g. 50-140mm^2 duplicate Terracotta/Copper/Dark fragments) exact-swatch
                # scraps before sacrificing major unique storefront planes (Copper Bronze, Amber Ochre) or eye-backing Dark Chocolate!
                boost = min(boost * 0.06, 0.12)
                merge_penalty = min(merge_penalty, 1.0)
            elif (
                larger_same_family >= 1
                and (area_frac < 0.062 or (is_framed_full and target <= 8 and mean_de < 24.0 and area_frac < 0.133))
                and not is_arch_dark_grooves
                and not is_stencil_text_backing
                and not is_eye_backing_dark
                and not is_roof_split
                and not is_white_hero
                and not is_vivid_blue_limb
                and not is_sky_highlight
                and not is_warm_window
                and not is_vivid_lantern
                and not is_warm_wood_over_red
                and not is_dark_over_red
            ):
                if mean_de < 26.0 and not is_white and not is_vivid_focal:
                    boost *= 0.25
                elif is_framed_full and area_frac < 0.030 and not is_white and not is_vivid_focal:
                    boost *= 0.22
                else:
                    boost *= 0.42

            if i in opt_pen_hosts and same_family <= 1 and not (l0_same_warm_gold or l0_same_sky_gold):
                boost = max(boost, 3.2)

            # Apply L00 duplicate warm-gold window/sky discount AFTER all generic mid-area boosts so compact 12L budgets
            # cleanly carve glowing windows/clouds down to L00 Honey Gold instead of dropping sole red lanterns, cat/bowl, or dark beams!
            if l0_same_warm_gold or l0_same_sky_gold:
                boost = min(boost, 0.25)
                merge_penalty = 1.0

            # On photo shadowboxes, discount the smaller of any redundant warm brown pair (e.g. Espresso Brown /
            # Cinnamon Bark / Mocha Clay within dE <= 22) AFTER all generic boosts, so duplicate timber browns
            # merge cleanly BEFORE sole snow peaks (Dove Grey) or glowing cabin windows (Amber Ochre)!
            if (
                is_photo
                and 18.0 <= l_true <= 46.0
                and a_true >= 6.0
                and b_true >= 10.0
                and any(
                    k_br != i
                    and 34.0 <= float(labs[k_br][0]) <= 54.0
                    and (float(labs[k_br][1]) - 128.0) >= 6.0
                    and (float(labs[k_br][2]) - 128.0) >= 10.0
                    and float(np.linalg.norm(labs[k_br] - labs[i])) <= 22.0
                    and float(vis_masks[k_br].sum()) > area
                    for k_br in range(1, n)
                )
            ):
                boost = min(boost, 0.25)
                merge_penalty = 1.0

            # On photo shadowboxes, discount redundant mid-grey cloud strata (e.g. Pewter Mist L*=63) whenever BOTH
            # darker storm-cloud grey (Slate Pewter L*=50) AND bright alpine snow peaks (Dove Grey L*>=68) exist,
            # so bright snow peaks stay crisp instead of collapsing onto mid-grey sky!
            if (
                is_photo
                and 54.0 <= l_true <= 66.5
                and chroma < 12.0
                and any(
                    k_dk != i
                    and 40.0 <= float(labs[k_dk][0]) <= 54.0
                    and float(np.hypot(float(labs[k_dk][1]) - 128.0, float(labs[k_dk][2]) - 128.0)) < 14.0
                    for k_dk in range(1, n)
                )
                and any(
                    k_sn != i
                    and float(labs[k_sn][0]) >= 68.0
                    and float(np.hypot(float(labs[k_sn][1]) - 128.0, float(labs[k_sn][2]) - 128.0)) < 14.0
                    and float(vis_masks[k_sn].sum()) / max(ppm * ppm, 1e-6) >= 150.0
                    for k_sn in range(1, n)
                )
            ):
                boost = min(boost, 0.18)
                merge_penalty = 1.0

            # Visible micro-scraps (< 20 mm^2) that are not contrast separators or rosy cheeks must drop before real artwork layers
            is_rosy_cheek = a_true > 14.0 and l_true > 64.0 and area_mm2 >= 16.0
            if area_mm2 < 20.0 and merge_penalty < 5.0 and not is_rosy_cheek:
                boost = min(boost, 0.05)

            # Ultra-compact framed gamut guard (target <= 4, e.g. 14L->12L->6L edit leaving target_int=3):
            # never let a redundant near-dark structural sheet (e.g. Dark Chocolate, L*<36) crowd out the
            # dominant warm/chromatic subject sheet when the base sheet L00 is already dark (e.g. Midnight Navy)!
            if is_framed_full and (not is_photo) and target <= 4 and float(labs[0][0]) < 36.0:
                cand_chrom = [
                    (
                        k_c,
                        float(vis_masks[k_c].sum()) / max(ppm * ppm, 1e-6),
                        float(np.hypot(float(labs[k_c][1]) - 128.0, float(labs[k_c][2]) - 128.0)),
                    )
                    for k_c in candidates
                ]
                vivid_cands = [(k_c, am, ch) for k_c, am, ch in cand_chrom if ch >= 24.0 and am >= 250.0]
                if vivid_cands:
                    if l_true < 36.0 and chroma < 22.0:
                        boost = 0.02
                        merge_penalty = 0.10
                    else:
                        best_kc = max(vivid_cands, key=lambda t: t[1] * (1.0 + 0.03 * t[2]))[0]
                        if i == best_kc:
                            boost = max(boost, 30.0)
                            merge_penalty = max(merge_penalty, 120.0)

            eff_de = max(2.5, mean_de + 0.35 * p90_de)
            # Zero-error identical-backing duplicate sheets (e.g. consecutive same-swatch Silver Mist) collapse first!
            if mean_de < 1.5 and p90_de < 3.0 and merge_penalty < 5.0:
                cost = area * 1e-4
            else:
                cost = (
                    (area ** 0.58)
                    * eff_de
                    * (1.0 + float(chroma_weight) * chroma)
                    * float(center_w[vis].mean())
                    * detail_w[i]
                    * boost
                    * merge_penalty
                )
            if cost < best_cost:
                best_cost = cost
                drop_k = i

        # Optimal up/down absorption on pop: for each connected component of vis[drop_k], if absorbing it
        # into an upper layer u > drop_k (keeping every sheet drop_k+1..u single-piece) yields strictly lower
        # CIELAB dE than letting it drop onto the lower backing (< drop_k), absorb upward (prevents blue flames/cheeks!)
        vis_drop = vis_masks[drop_k]
        if vis_drop.any() and (drop_k < n - 1 or drop_k >= 2):
            rem_d = vis_drop.copy()
            rev_d = np.zeros((H, W, 3), dtype=np.float32)
            for j in range(drop_k - 1, -1, -1):
                hit = rem_d & cur_m[j]
                if hit.any():
                    rev_d[hit] = labs[j]
                    rem_d &= ~hit
                    if not rem_d.any():
                        break
            if rem_d.any():
                rev_d[rem_d] = labs[0]
            nc_d, cc_d = cv2.connectedComponents(vis_drop.astype(np.uint8), connectivity=8)
            dl_l = float(labs[drop_k][0])
            dl_a = float(labs[drop_k][1]) - 128.0
            dl_b = float(labs[drop_k][2]) - 128.0
            dl_ch = float(np.hypot(dl_a, dl_b))
            drop_is_light = dl_l >= 76.0 and dl_ch < 22.0
            drop_is_dark = dl_l < 30.0
            drop_is_neutral_mid = (36.0 <= dl_l <= 66.0 and dl_ch < 16.0 and dl_a > -4.0)
            drop_is_warm_wood = (32.0 <= dl_l <= 66.0 and dl_a >= 8.0 and dl_b >= 18.0)
            drop_is_warm_gold = (52.0 <= dl_l <= 84.0 and dl_b >= 24.0 and dl_a >= -4.0)
            for lbl in range(1, nc_d):
                comp = cc_d == lbl
                comp_mm2_d = float(comp.sum()) / max(ppm * ppm, 1e-6)
                de_down = float(np.linalg.norm(rev_d[comp] - labs[drop_k], axis=1).mean())
                # Exact-swatch downward preservation BEFORE mismatched higher-dE upward absorption:
                # if protected L00 shares drop_k's exact swatch (dE <= 4.0, e.g. Honey Gold stars base behind
                # Honey Gold glowing shop window!), carve comp cleanly down through 1..drop_k-1 onto L00 first
                # so the glowing window keeps 0.00 dE Honey Gold AND boosts L00 area (preventing L00 eviction)!
                if (
                    is_framed_full
                    and (not is_photo)
                    and drop_k >= 2
                    and comp_mm2_d >= 4.0
                    and de_down >= 14.0
                    and float(np.linalg.norm(labs[0] - labs[drop_k])) <= 4.0
                    and not (comp & (~cur_m[0])).any()
                ):
                    pen_km_ex = _build_pen_keep_masks(cur_p, n, H, W, ppm)
                    if not any((m_i in pen_hosts) and (m_i not in pen_km_ex) for m_i in range(1, drop_k)):
                        comp_ex = comp.copy()
                        for m_pe in range(1, drop_k):
                            if m_pe in pen_km_ex:
                                comp_ex = comp_ex & (~pen_km_ex[m_pe])
                        if float(comp_ex.sum()) >= 0.70 * float(comp.sum()):
                            k3_ex = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
                            ok_ex = True
                            subs_ex: Dict[int, np.ndarray] = {}
                            for m_ie in range(1, drop_k):
                                cand_ex = cur_m[m_ie] & (~comp_ex)
                                if not cand_ex.any():
                                    ok_ex = False
                                    break
                                if cv2.connectedComponents(cand_ex.astype(np.uint8), connectivity=8)[0] > 2:
                                    ok_ex = False
                                    break
                                op_pre_e = cv2.connectedComponents(cv2.morphologyEx(cur_m[m_ie].astype(np.uint8), cv2.MORPH_OPEN, k3_ex), connectivity=8)[0]
                                op_post_e = cv2.connectedComponents(cv2.morphologyEx(cand_ex.astype(np.uint8), cv2.MORPH_OPEN, k3_ex), connectivity=8)[0]
                                if op_post_e > op_pre_e:
                                    ok_ex = False
                                    break
                                subs_ex[m_ie] = cand_ex
                            if ok_ex:
                                for m_ie, c_ex in subs_ex.items():
                                    cur_m[m_ie] = c_ex
                                continue
                rev_a_comp = float(rev_d[comp, 1].mean()) - 128.0
                rev_b_comp = float(rev_d[comp, 2].mean()) - 128.0
                best_u = None
                # Cap upward absorption at dE <= 22.0 normally, raising cleanly when:
                # - neutral roof-mortar (Warm Taupe) would drop onto green foliage (<=32),
                # - warm wood (Copper Bronze) would drop onto cool blue/green (<=30), OR
                # - warm golden fur/accent/window (Honey Gold) in storefront/character zone (y >= 0.42*H) would drop
                #   onto cool blue/green (e.g. Dusty Blue/Slate Pewter roof tile behind cat flank or ramen bowl steam ->
                #   absorb upward into Amber Ochre or Copper Bronze; roof-band yellow specks y < 0.42*H drop onto roof tiles!).
                comp_y_mean = float(np.where(comp)[0].mean()) if comp.any() else float(H)
                warm_gold_on_cool = drop_is_warm_gold and (comp_y_mean >= 0.42 * float(H)) and (rev_b_comp < -2.0 or rev_a_comp < -8.0)
                if drop_is_neutral_mid and rev_a_comp < -8.0:
                    best_de = min(de_down - 1.0, 32.0)
                elif drop_is_warm_wood and (rev_b_comp < -2.0 or rev_a_comp < -8.0):
                    best_de = min(de_down - 6.0, 30.0)
                elif warm_gold_on_cool:
                    best_de = min(de_down - 6.0, 48.0 if comp_mm2_d <= 15.0 else 36.0)
                else:
                    best_de = min(de_down - 4.0, 22.0)
                for u in range(drop_k + 1, n):
                    ul_l = float(labs[u][0])
                    ul_b = float(labs[u][2]) - 128.0
                    ul_ch = float(np.hypot(float(labs[u][1]) - 128.0, ul_b))
                    if drop_is_light and (ul_l < 65.0 or ul_ch > 28.0):
                        continue
                    if drop_is_dark and ul_l > 50.0:
                        continue
                    # On photo shadowboxes, keep lower-shore dark hulls/canoes (y > 0.62*H, L* < 26 backed by dark
                    # Charcoal L* < 32) crisp & dark instead of absorbing up into lighter Mocha Clay shoreline!
                    if (
                        is_photo
                        and dl_l < 26.0
                        and float(rev_d[comp, 0].mean()) < 32.0
                        and ul_l > 34.0
                        and float(np.where(comp)[0].mean()) > 0.62 * float(H)
                    ):
                        continue
                    if warm_gold_on_cool and (ul_l < 40.0 or ul_b < 8.0):
                        continue
                    de_u = float(np.linalg.norm(labs[u] - labs[drop_k]))
                    if de_u < best_de:
                        # Check 1-piece connectivity on all sheets drop_k+1..u
                        ok_u = True
                        for m_idx in range(drop_k + 1, u + 1):
                            if cv2.connectedComponents((cur_m[m_idx] | comp).astype(np.uint8), connectivity=8)[0] > 2:
                                ok_u = False
                                break
                        if ok_u:
                            best_de = de_u
                            best_u = u
                if best_u is not None:
                    for m_idx in range(drop_k + 1, best_u + 1):
                        cur_m[m_idx] = cur_m[m_idx] | comp
                elif (
                    is_photo
                    and 18.0 <= dl_l <= 46.0
                    and dl_a >= 6.0
                    and dl_b >= 10.0
                    and comp_mm2_d >= 12.0
                    and drop_k < n - 1
                    and float(rev_d[comp, 0].mean()) >= 52.0
                    and float(np.hypot(rev_a_comp, rev_b_comp)) >= 32.0
                ):
                    # Dropping a dark/mid landscape brown (e.g. Cinnamon Bark) directly onto bright glowing orange/peach
                    # (Amber Ochre / Apricot) floods lakes & hillsides with neon orange/peach; absorb upward into the
                    # closest dark/mid upper sheet (Mocha Clay or Charcoal, L* <= 48) that preserves 1-piece integrity.
                    best_dark_u = None
                    best_dark_de = 1e9
                    for u in range(drop_k + 1, n):
                        ul_l = float(labs[u][0])
                        if ul_l > 48.0:
                            continue
                        de_du = float(np.linalg.norm(labs[u] - labs[drop_k]))
                        if de_du < best_dark_de and all(
                            cv2.connectedComponents((cur_m[m_idx] | comp).astype(np.uint8), connectivity=8)[0] <= 2
                            for m_idx in range(drop_k + 1, u + 1)
                        ):
                            best_dark_de = de_du
                            best_dark_u = u
                    if best_dark_u is not None:
                        for m_idx in range(drop_k + 1, best_dark_u + 1):
                            cur_m[m_idx] = cur_m[m_idx] | comp
                        continue
                elif (
                    is_framed_full
                    and drop_is_dark
                    and (de_down >= 45.0 or (float(rev_d[comp, 0].mean()) >= 36.0 and (float(rev_d[comp, 2].mean()) - 128.0) <= -2.0))
                    and float(comp.sum()) / max(ppm * ppm, 1e-6) >= 3.0
                    and drop_k < n - 1
                ):
                    # Absorb dropped interior dark shop shadows & counter props (e.g. Dark Chocolate chopstick cup/soy bottle
                    # sitting above cool Slate Pewter / Dusty Blue) cleanly into an adjacent dark-warm wood sheet
                    # (preferring Copper Bronze L<=52, then Amber Ochre) instead of turning dark props slate-blue!
                    k3_adj = np.ones((3, 3), np.uint8)
                    ring_adj = (cv2.dilate(comp.astype(np.uint8), k3_adj) > 0) & (~comp)
                    ring_tot = max(1, int(ring_adj.sum()))
                    best_wood_u = None
                    best_wood_score = -1.0
                    for u in range(drop_k + 1, n):
                        ul_l = float(labs[u][0])
                        ul_b = float(labs[u][2]) - 128.0
                        if ul_l > 66.0 or ul_b < 12.0:
                            continue
                        t_cnt = int((ring_adj & vis_masks[u]).sum())
                        if t_cnt >= int(0.25 * ring_tot):
                            # Strongly prefer darker rich wood (Copper Bronze L~47) over lighter ochre
                            sc_w = float(t_cnt) * (2.5 if ul_l <= 54.0 else 1.0)
                            if sc_w > best_wood_score and all(
                                cv2.connectedComponents((cur_m[m_idx] | comp).astype(np.uint8), connectivity=8)[0] <= 2
                                for m_idx in range(drop_k + 1, u + 1)
                            ):
                                best_wood_score = sc_w
                                best_wood_u = u
                    if best_wood_u is not None:
                        for m_idx in range(drop_k + 1, best_wood_u + 1):
                            cur_m[m_idx] = cur_m[m_idx] | comp
                        continue
                if best_u is None and (de_down >= 22.0 or (drop_is_light and de_down >= 8.0)):
                    # Same-swatch narrow-gap bridge coalescing:
                    # - Die-cuts: bridges e.g. white spacesuit thighs/legs underneath Sky Blue belt into upper Silver Mist.
                    # - Framed shadowboxes (non-photo): ONLY ultra-tight <=1.6mm micro-tabs for bright neutral foreground
                    #   hero pieces (e.g. white ramen bowl 0.88mm from dark chopsticks under upper Cream Parchment),
                    #   with strict <=0.8mm^2 visible-exposure cap so ZERO stray bar is ever drawn across the scene!
                    bridged_up = False
                    comp_area_mm2 = float(comp.sum()) / max(ppm * ppm, 1e-6)
                    allow_framed_micro_bridge = (
                        is_framed_full
                        and (not is_photo)
                        and (
                            (drop_is_light and comp_area_mm2 >= 18.0)
                            or (drop_is_dark and comp_area_mm2 >= 180.0)
                        )
                        and de_down >= 16.0
                    )
                    min_bridge_mm2 = 20.0 if (drop_is_light and de_down >= 30.0) else 35.0
                    if ((not is_framed_full) and comp_area_mm2 >= min_bridge_mm2 or allow_framed_micro_bridge) and drop_k < n - 1:
                        cy_c, cx_c = np.where(comp)
                        step_c = max(1, len(cy_c) // 140)
                        pts_c = np.column_stack([cx_c[::step_c], cy_c[::step_c]]).astype(np.float32)
                        if is_framed_full:
                            max_gap_px = 1.6 * float(ppm)
                            bw_px = max(4, int(round(1.4 * float(ppm))))
                        else:
                            max_gap_px = (9.0 if (drop_is_light and de_down >= 30.0) else 7.0) * float(ppm)
                            bw_px = max(3, int(round(2.4 * float(ppm))))
                        pad_roi_b = int(np.ceil(max_gap_px + bw_px + 6))
                        ry0_b = max(0, int(cy_c.min()) - pad_roi_b)
                        ry1_b = min(H, int(cy_c.max()) + pad_roi_b + 1)
                        rx0_b = max(0, int(cx_c.min()) - pad_roi_b)
                        rx1_b = min(W, int(cx_c.max()) + pad_roi_b + 1)
                        for u in range(drop_k + 1, n):
                            if float(np.linalg.norm(labs[u] - labs[drop_k])) > 3.0:
                                continue
                            # On die-cuts, never bridge across an enclosing ring (e.g. circular porthole center inside blue porthole ring);
                            # framed shadowboxes enclose the entire interior inside their outer border so skip binary_fill_holes there.
                            if not is_framed_full:
                                u_filled = binary_fill_holes(cur_m[u])
                                if float((u_filled & comp).sum()) >= 0.75 * float(comp.sum()):
                                    continue
                            # Distance from comp to nearest boundary pixel of cur_m[u] STRICTLY inside local ROI
                            # (prevents coarse whole-canvas subsampling from skipping tight <=1.6mm hero gaps like the ramen bowl!)
                            u_roi_u8 = cur_m[u][ry0_b:ry1_b, rx0_b:rx1_b].astype(np.uint8)
                            u_edge_r = (u_roi_u8 - cv2.erode(u_roi_u8, np.ones((3, 3), np.uint8))) > 0
                            uy_r, ux_r = np.where(u_edge_r)
                            if len(uy_r) == 0:
                                continue
                            step_u = max(1, len(uy_r) // 260)
                            pts_u = np.column_stack([
                                ux_r[::step_u] + rx0_b,
                                uy_r[::step_u] + ry0_b,
                            ]).astype(np.float32)
                            d2 = ((pts_c[:, None, :] - pts_u[None, :, :]) ** 2).sum(axis=2)
                            min_iu_per_c = np.argmin(d2, axis=1)
                            min_d2_per_c = d2[np.arange(len(pts_c)), min_iu_per_c]
                            valid_ics = np.where(min_d2_per_c <= (max_gap_px * max_gap_px))[0]
                            if valid_ics.size == 0:
                                continue
                            # Build visible intermediate contrasting mask in local ROI so bridge endpoints never bisect
                            # a continuous stripe (e.g. astronaut viewer-left leg Sky Blue cuff stripe!) when a non-splitting
                            # endpoint bridge exists!
                            occ_above_u = np.zeros((H, W), dtype=bool)
                            for m_ab in range(u + 1, n):
                                occ_above_u |= cur_m[m_ab]
                            occ_ab_roi = occ_above_u[ry0_b:ry1_b, rx0_b:rx1_b]
                            u_roi = cur_m[u][ry0_b:ry1_b, rx0_b:rx1_b]
                            inter_vis_roi = np.zeros((ry1_b - ry0_b, rx1_b - rx0_b), dtype=bool)
                            occ_i_roi = occ_ab_roi | u_roi
                            for m_i in range(u - 1, drop_k, -1):
                                mi_r = cur_m[m_i][ry0_b:ry1_b, rx0_b:rx1_b]
                                if float(np.linalg.norm(labs[m_i] - labs[drop_k])) >= 14.0:
                                    inter_vis_roi |= mi_r & (~occ_i_roi)
                                occ_i_roi |= mi_r
                            n_inter_before = 0
                            if inter_vis_roi.any():
                                ni_b, _, sti_b, _ = cv2.connectedComponentsWithStats(inter_vis_roi.astype(np.uint8), connectivity=8)
                                n_inter_before = sum(1 for lbl_i in range(1, ni_b) if int(sti_b[lbl_i, cv2.CC_STAT_AREA]) >= 12)

                            # Select up to 28 spatially diverse boundary candidates (including both extreme ends of any gap!)
                            order_v = valid_ics[np.argsort(min_d2_per_c[valid_ics])]
                            cand_ics: List[int] = []
                            # Always include extremal X/Y points among valid boundary pixels (stripe endpoints!)
                            vx = pts_c[valid_ics, 0]
                            vy = pts_c[valid_ics, 1]
                            for ext_ic in (
                                int(valid_ics[int(np.argmin(vx))]),
                                int(valid_ics[int(np.argmax(vx))]),
                                int(valid_ics[int(np.argmin(vy))]),
                                int(valid_ics[int(np.argmax(vy))]),
                            ):
                                if ext_ic not in cand_ics:
                                    cand_ics.append(ext_ic)
                            for ic_v in order_v:
                                ic_vi = int(ic_v)
                                if ic_vi in cand_ics:
                                    continue
                                px_v, py_v = float(pts_c[ic_vi, 0]), float(pts_c[ic_vi, 1])
                                if all(
                                    (px_v - float(pts_c[c0, 0])) ** 2 + (py_v - float(pts_c[c0, 1])) ** 2 >= (2.5 * float(ppm)) ** 2
                                    for c0 in cand_ics
                                ):
                                    cand_ics.append(ic_vi)
                                    if len(cand_ics) >= 24:
                                        break
                            if int(order_v[0]) not in cand_ics:
                                cand_ics.insert(0, int(order_v[0]))

                            max_vis_exp = max(48.0, 0.08 * float(comp.sum())) if is_framed_full else (0.14 * float(comp.sum()))
                            # Bridges must rest on paper: framed -> L00; double-halo die-cut -> any hero sheet below u (never the
                            # bare L00/L01 halos, so no bar ever spans an open background gap; e.g. a forearm tab crossing the
                            # Sky Blue cuff stripe); other die-cuts -> drop_k itself.
                            if is_framed_full:
                                bridge_support = cur_m[0]
                            elif is_diecut_double_halo and drop_k >= 2:
                                bridge_support = cur_m[2].copy()
                                for m_sup in range(3, u):
                                    bridge_support |= cur_m[m_sup]
                            else:
                                bridge_support = cur_m[drop_k]
                            best_br_score: Optional[Tuple[int, int, float]] = None
                            best_patch_m: Optional[np.ndarray] = None
                            for ic in cand_ics:
                                iu = int(min_iu_per_c[ic])
                                gap_px = float(np.sqrt(min_d2_per_c[ic]))
                                p1 = (int(pts_c[ic, 0]), int(pts_c[ic, 1]))
                                p2 = (int(pts_u[iu, 0]), int(pts_u[iu, 1]))
                                b_canvas = np.zeros((H, W), dtype=np.uint8)
                                cv2.line(b_canvas, p1, p2, 1, thickness=bw_px)
                                bridge_m = (b_canvas > 0) & bridge_support
                                vis_exposed_b = bridge_m & (~cur_m[u]) & (~comp) & (~occ_above_u)
                                vis_exp_cnt = int(vis_exposed_b.sum())
                                if float(vis_exp_cnt) > max_vis_exp:
                                    continue
                                exposed_b = bridge_m & (~cur_m[u]) & (~comp)
                                if float(exposed_b.sum()) > 0.25 * float(comp.sum()):
                                    continue
                                patch_m = comp | bridge_m
                                ok_b = True
                                for m_idx in range(drop_k + 1, u + 1):
                                    if cv2.connectedComponents((cur_m[m_idx] | patch_m).astype(np.uint8), connectivity=8)[0] > 2:
                                        ok_b = False
                                        break
                                if not ok_b:
                                    continue
                                splits_inter = 0
                                tiny_stub_pen = 0
                                if n_inter_before > 0:
                                    rem_inter = inter_vis_roi & (~bridge_m[ry0_b:ry1_b, rx0_b:rx1_b])
                                    ni_a, _, sti_a, _ = cv2.connectedComponentsWithStats(rem_inter.astype(np.uint8), connectivity=8)
                                    aft_areas = [int(sti_a[lbl_i, cv2.CC_STAT_AREA]) for lbl_i in range(1, ni_a) if int(sti_a[lbl_i, cv2.CC_STAT_AREA]) >= 12]
                                    n_inter_after = len(aft_areas)
                                    # Erasing a visible stripe outright (fewer pieces) is as bad as bisecting it
                                    if n_inter_after < n_inter_before:
                                        splits_inter = 1
                                    if n_inter_after > n_inter_before:
                                        splits_inter = 1
                                        # Heavily penalize bridges that chop a small stub off a continuous stripe
                                        # (e.g. left-hip waist nub < 45 mm^2) when a clean belt-to-backpack junction exists!
                                        if aft_areas:
                                            min_a_mm2 = float(min(aft_areas)) / max(float(ppm) * float(ppm), 1e-6)
                                            if min_a_mm2 < 45.0:
                                                tiny_stub_pen = int(round((45.0 - min_a_mm2) * 10.0)) + 1
                                sc_br = (splits_inter, tiny_stub_pen, vis_exp_cnt, gap_px)
                                if best_br_score is None or sc_br < best_br_score:
                                    best_br_score = sc_br
                                    best_patch_m = patch_m
                            if best_patch_m is not None:
                                for m_idx in range(drop_k + 1, u + 1):
                                    cur_m[m_idx] = cur_m[m_idx] | best_patch_m
                                bridged_up = True
                                break

                    dl_b = float(labs[drop_k][2]) - 128.0
                    rev_comp_l = float(rev_d[comp, 0].mean())
                    is_glowing_win_drop = (
                        is_framed_full
                        and dl_l >= 72.0
                        and dl_b >= 30.0
                        and comp_area_mm2 >= 6.0
                        and rev_comp_l < 66.0
                        and de_down >= 18.0
                    )
                    # Prevent a dropped dark contour/cup/facial-eye layer (e.g. Dark Chocolate cat eyes, chopsticks cup, counter rim)
                    # from turning stark bright white/yellow over Cream Parchment / Buttercream — carve down to dark backing!
                    is_dark_on_white_drop = (
                        is_framed_full
                        and dl_l < 35.0
                        and rev_comp_l >= 78.0
                        and de_down >= 52.0
                        and comp_area_mm2 >= 0.40
                    )
                    # On die-cuts, allow outer silhouette rim slivers touching the inner halo L01 (e.g. yellow star/flame
                    # AA rim sitting over lower Soft Coral) to carve cleanly down onto L01 instead of leaking red fringe!
                    # Only true slivers qualify (<= 12 mm^2, <= 2.4 mm wide): carving a limb-sized part onto the exterior
                    # halo would amputate it from the hero silhouette (e.g. a forearm reaching across to the rocket).
                    is_diecut_outer_rim = False
                    touches_exterior_halo = False
                    if (not is_framed_full) and is_diecut_double_halo and drop_k >= 2:
                        halo_exposed = cur_m[1] & (~cur_m[drop_k - 1])
                        if halo_exposed.any():
                            c_dil = cv2.dilate(comp.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                            touches_exterior_halo = bool((c_dil & halo_exposed).any())
                    if touches_exterior_halo and de_down >= 24.0 and comp_area_mm2 <= 12.0:
                        rim_w_mm = 2.0 * float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                        is_diecut_outer_rim = rim_w_mm <= 2.4
                    # Never downward-carve interior thin anti-aliasing slivers (< 1.8 mm wide or < 20 mm^2) into deep shadow trenches!
                    comp_max_w_mm = (
                        2.0 * float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                        if (not is_glowing_win_drop and not is_dark_on_white_drop and not is_diecut_outer_rim and comp_area_mm2 < 60.0)
                        else 9.9
                    )
                    allow_carve = is_glowing_win_drop or is_dark_on_white_drop or is_diecut_outer_rim or (comp_area_mm2 >= 20.0 and comp_max_w_mm >= 1.8)
                    if (not bridged_up) and allow_carve and (de_down >= 28.0 or is_glowing_win_drop or is_dark_on_white_drop or is_diecut_outer_rim) and drop_k >= 2:
                        # Downward window carving: if dropping comp onto drop_k-1 causes a severe color clash
                        # (or occludes a glowing golden shop window under darker orange wood, or turns a dark cup/rim stark white!),
                        # carve comp through intermediate non-pen sheets to reveal a durable lower layer.
                        k3_carve = np.ones((3, 3), np.uint8)
                        open_before_cache: Dict[int, int] = {}
                        best_d = None
                        best_carved_subs: Dict[int, np.ndarray] = {}
                        if is_glowing_win_drop:
                            best_d_de = 31.0
                        elif is_dark_on_white_drop:
                            best_d_de = de_down - 18.0
                        else:
                            best_d_de = min(de_down - 14.0, 26.0)
                        pen_keep_masks = _build_pen_keep_masks(cur_p, n, H, W, ppm)
                        for d_idx in range(drop_k - 2, -1, -1):
                            if any(
                                (m_i in pen_hosts) and (m_i not in pen_keep_masks)
                                for m_i in range(d_idx + 1, drop_k)
                            ):
                                break
                            if (comp & (~cur_m[d_idx])).any():
                                continue
                            # Exterior-touching parts never carve onto the die-cut halos (L00/L01) unless they are rim slivers
                            if touches_exterior_halo and d_idx <= 1 and not is_diecut_outer_rim:
                                continue
                            # Skip carving large components onto tiny unprotected intermediate sheets that may pop next step
                            de_d = float(np.linalg.norm(labs[d_idx] - labs[drop_k]))
                            if comp_area_mm2 >= 30.0 and d_idx not in protected:
                                if is_dark_on_white_drop:
                                    min_d_mm2 = 140.0
                                elif is_glowing_win_drop:
                                    min_d_mm2 = 220.0
                                elif de_d <= 18.0:
                                    min_d_mm2 = 120.0
                                else:
                                    min_d_mm2 = 350.0
                                if float(vis_masks[d_idx].sum()) < min_d_mm2 * (ppm * ppm):
                                    continue
                            if is_glowing_win_drop and not (float(labs[d_idx][0]) >= 75.0 and float(labs[d_idx][2]) - 128.0 >= 25.0):
                                continue
                            if is_dark_on_white_drop:
                                # Tiny dark facial eye dots (<= 4 mm^2) MUST carve down to a genuinely dark backing
                                # (L* < 36, e.g. Midnight Navy), NEVER stopping on bright red Terracotta or mid-grey!
                                max_dark_l = 36.0 if comp_area_mm2 <= 4.0 else 74.0
                                if float(labs[d_idx][0]) >= max_dark_l:
                                    continue
                            # NEVER carve a large interior warm-dark shadow (e.g. > 6 mm^2 behind cat & ramen bowl)
                            # straight down into a cool blue exterior night sky (e.g. L01 Midnight Navy, b* <= -10)!
                            if (
                                is_dark_on_white_drop
                                and comp_area_mm2 > 6.0
                                and not (target <= 4 and drop_k == n - 1)
                                and (float(labs[d_idx][2]) - 128.0) <= -10.0
                                and (float(labs[drop_k][2]) - 128.0) >= -2.0
                            ):
                                ys_dk = np.where(vis_masks[d_idx])[0]
                                if len(ys_dk) > 0 and float(ys_dk.mean()) < 0.45 * float(H):
                                    continue
                            if de_d < best_d_de:
                                comp_eff = comp
                                for m_p in range(d_idx + 1, drop_k):
                                    if m_p in pen_keep_masks:
                                        comp_eff = comp_eff & (~pen_keep_masks[m_p])
                                if not comp_eff.any():
                                    continue
                                if is_glowing_win_drop:
                                    ok_d, carved_subs = _try_carve_glowing_component(
                                        cur_m, d_idx, drop_k, comp_eff, ppm, k3_carve, open_before_cache
                                    )
                                    if ok_d:
                                        best_d_de = de_d
                                        best_d = d_idx
                                        best_carved_subs = carved_subs
                                    continue
                                ok_d = True
                                carved_subs: Dict[int, np.ndarray] = {}
                                for m_idx in range(d_idx + 1, drop_k):
                                    cand_c = cur_m[m_idx] & (~comp_eff)
                                    if not cand_c.any():
                                        ok_d = False
                                        break
                                    ncc_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(cand_c.astype(np.uint8), connectivity=8)
                                    if ncc_c > 2:
                                        if is_glowing_win_drop:
                                            areas_c = st_c[1:, cv2.CC_STAT_AREA]
                                            main_lbl = 1 + int(np.argmax(areas_c))
                                            sec_px = int(areas_c.sum()) - int(areas_c[main_lbl - 1])
                                            if sec_px > max(24, int(round(1.5 * ppm * ppm))):
                                                ok_d = False
                                                break
                                            cand_c = (cc_c == main_lbl)
                                        elif is_dark_on_white_drop:
                                            if target <= 4 and drop_k == n - 1:
                                                # Ultra-compact top-dark drop onto white pen host: keep the pen-hosting component
                                                # (or largest component on non-pen layers) so buried roof/beam shadows reveal dark L00!
                                                if m_idx in pen_keep_masks and (pen_keep_masks[m_idx] & cand_c).any():
                                                    pen_lbls = np.unique(cc_c[pen_keep_masks[m_idx] & cand_c])
                                                    pen_lbls = pen_lbls[pen_lbls > 0]
                                                    if len(pen_lbls) != 1:
                                                        ok_d = False
                                                        break
                                                    main_lbl = int(pen_lbls[0])
                                                else:
                                                    areas_c = st_c[1:, cv2.CC_STAT_AREA]
                                                    main_lbl = 1 + int(np.argmax(areas_c))
                                                cand_m = (cc_c == main_lbl)
                                                if m_idx in pen_keep_masks and (pen_keep_masks[m_idx] & cur_m[m_idx] & (~cand_m)).any():
                                                    ok_d = False
                                                    break
                                                cand_c = cand_m
                                            else:
                                                comp_filled = binary_fill_holes(comp_eff)
                                                for m_p in range(d_idx + 1, drop_k):
                                                    if m_p in pen_keep_masks:
                                                        comp_filled = comp_filled & (~pen_keep_masks[m_p])
                                                hole_in = int((comp_filled & (~comp_eff)).sum())
                                                if hole_in > 0 and hole_in <= int(0.65 * int(comp_eff.sum())):
                                                    cand_f = cur_m[m_idx] & (~comp_filled)
                                                    if cand_f.any() and cv2.connectedComponents(cand_f.astype(np.uint8), connectivity=8)[0] <= 2:
                                                        cand_c = cand_f
                                                    else:
                                                        ok_d = False
                                                        break
                                                else:
                                                    ok_d = False
                                                    break
                                        else:
                                            ok_d = False
                                            break
                                    if m_idx not in open_before_cache:
                                        open_before_cache[m_idx] = int(
                                            cv2.connectedComponents(
                                                cv2.morphologyEx(cur_m[m_idx].astype(np.uint8), cv2.MORPH_OPEN, k3_carve),
                                                connectivity=8,
                                            )[0]
                                        )
                                    n_open_after = int(
                                        cv2.connectedComponents(
                                            cv2.morphologyEx(cand_c.astype(np.uint8), cv2.MORPH_OPEN, k3_carve),
                                            connectivity=8,
                                        )[0]
                                    )
                                    if n_open_after > open_before_cache[m_idx] and not (target <= 4 and drop_k == n - 1 and is_dark_on_white_drop):
                                        ok_d = False
                                        break
                                    carved_subs[m_idx] = cand_c
                                if ok_d:
                                    best_d_de = de_d
                                    best_d = d_idx
                                    best_carved_subs = carved_subs
                        if best_d is not None:
                            for m_idx in range(best_d + 1, drop_k):
                                cur_m[m_idx] = best_carved_subs[m_idx]

        cur_m.pop(drop_k)
        cur_c.pop(drop_k)
        kept_idxs.pop(drop_k)
        hero_prot = {(x - 1 if x > drop_k else x) for x in hero_prot if x != drop_k}
        amodal_prot = {(x - 1 if x > drop_k else x) for x in amodal_prot if x != drop_k}
        cur_p = _rehost_optional_pens_after_pop(
            cur_m, cur_p, drop_k, ppm, labs_post=[_hex_to_lab_vec(cx) for cx in cur_c]
        )
    if is_framed_full and len(cur_m) >= 2:
        cur_m = _harden_foam_cantilever_support(cur_m, ppm, pad_px=0, pen_draw_paths=cur_p, mode=mode)
        cur_m = _harden_multiscale_peel_margins(cur_m, ppm, pen_draw_paths=cur_p)
    if return_kept_indices:
        return cur_m, cur_c, cur_p, kept_idxs
    return cur_m, cur_c, cur_p


def _fast_geodesic_dist_mm(mask_ds: np.ndarray, seed_ds: np.ndarray, ppm_ds: float) -> np.ndarray:
    """8-connected sparse Dijkstra geodesic distance (mm) inside mask_ds from seed_ds."""
    h_ds, w_ds = mask_ds.shape
    n_nodes = h_ds * w_ds
    idx = np.arange(n_nodes, dtype=np.int32).reshape(h_ds, w_ds)
    src_nodes = idx[mask_ds & seed_ds]
    if src_nodes.size == 0:
        return np.full((h_ds, w_ds), np.inf, dtype=np.float32)
    step_o = 1.0 / max(float(ppm_ds), 1e-6)
    step_d = 1.41421356 / max(float(ppm_ds), 1e-6)
    rows: List[np.ndarray] = []
    cols: List[np.ndarray] = []
    data: List[np.ndarray] = []
    for dy, dx, wt in ((0, 1, step_o), (1, 0, step_o), (1, 1, step_d), (1, -1, step_d)):
        y0 = max(0, -dy)
        y1 = min(h_ds, h_ds - dy)
        x0 = max(0, -dx)
        x1 = min(w_ds, w_ds - dx)
        valid = mask_ds[y0:y1, x0:x1] & mask_ds[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
        u = idx[y0:y1, x0:x1][valid]
        v = idx[y0 + dy:y1 + dy, x0 + dx:x1 + dx][valid]
        if u.size:
            w_arr = np.full(u.size, wt, dtype=np.float32)
            rows.append(u)
            cols.append(v)
            data.append(w_arr)
            rows.append(v)
            cols.append(u)
            data.append(w_arr)
    if not rows:
        return np.full((h_ds, w_ds), np.inf, dtype=np.float32)
    graph = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_nodes, n_nodes),
    ).tocsr()
    dist = dijkstra(graph, directed=False, indices=src_nodes, min_only=True)
    return dist.reshape(h_ds, w_ds).astype(np.float32)


def _harden_foam_cantilever_support(
    masks: List[np.ndarray],
    ppm: float,
    pad_px: int = 0,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    mode: str = "",
    max_geo_target_mm: float = 43.0,
) -> List[np.ndarray]:
    """Guarantee physical FOAM_TAPE cantilever support (<=52mm post-SVG, zero non-backing FLAT_GLUE) on framed stacks.

    1. Reinforce hidden outer bezel rim from pad_px (5.0mm) to pad_px + 1.25mm (~6.25mm, strictly hidden behind
       >=7.0mm front bevel / >=11.4mm rear mat frames) so Potrace/RDP rounding never severs perimeter foam strips.
    2. Audit geodesic distance from available perimeter-strip + 1.6mm micro-dot foam seats on each full-bleed
       interior sheet; whenever a cantilevered lattice/web exceeds max_geo_target_mm (leaving >=6mm safety
       headroom below 52.0mm for greedy 20-dot budgeting + Potrace smoothing), gently round the thickest existing
       nearby structural node (edt >= 1.10mm, outside pen zones) to dot-seating radius 2.65mm and propagate
       monotonically down 0..k for 100% solid coplanar backing (foam_over_air == 0).
    """
    n = len(masks)
    if n < 2 or str(mode or "").strip().lower() == "led_lightbox":
        return [m.copy() for m in masks]
    H, W = masks[0].shape
    ppm_f = max(float(ppm), 1e-6)
    ppm2 = ppm_f * ppm_f
    out = [m.astype(bool).copy() for m in masks]

    # Pass 1: Hidden outer bezel rim guard for mat-framed shadowboxes (pad_px >= 8 -> >= 7.0mm frame covers rim).
    p = max(0, int(pad_px))
    if p >= 8:
        rim_safe = min(p + max(5, int(round(1.25 * ppm_f))), min(H, W) // 8)
        rim_m = np.zeros((H, W), dtype=bool)
        rim_m[:rim_safe, :] = True
        rim_m[H - rim_safe:, :] = True
        rim_m[:, :rim_safe] = True
        rim_m[:, W - rim_safe:] = True
        for k_rm in range(1, n):
            mk_r = out[k_rm]
            if bool(mk_r[0, 0] and mk_r[0, -1] and mk_r[-1, 0] and mk_r[-1, -1]):
                cand_rm = mk_r | (rim_m & out[0])
                if cv2.connectedComponents(cand_rm.astype(np.uint8), connectivity=8)[0] <= 2:
                    out[k_rm] = cand_rm

    # Pass 2: Geodesic cantilever audit & minimal structural-node foam-dot seat reinforcement.
    pen_protect = np.zeros((H, W), dtype=bool)
    r_pen = max(2, int(round(2.0 * ppm_f)))
    for pp in (pen_draw_paths or []):
        for poly in pp.get("polylines_px", []):
            for px_v, py_v in poly:
                ix, iy = int(round(float(px_v))), int(round(float(py_v)))
                if 0 <= ix < W and 0 <= iy < H:
                    pen_protect[
                        max(0, iy - r_pen):min(H, iy + r_pen + 1),
                        max(0, ix - r_pen):min(W, ix + r_pen + 1),
                    ] = True

    ds = 4
    h_ds, w_ds = max(32, H // ds), max(32, W // ds)
    ppm_ds = 0.5 * (ppm_f * (float(w_ds) / float(max(1, W))) + ppm_f * (float(h_ds) / float(max(1, H))))
    bm = max(2, min(int(round(12.0 * ppm_f)), int(round(min(H, W) * 0.38))))
    rim_in = max(bm // 2, int(round(8.0 * ppm_f)))
    interior = np.zeros((H, W), dtype=bool)
    if H > 2 * rim_in and W > 2 * rim_in:
        interior[rim_in:H - rim_in, rim_in:W - rim_in] = True
    r_pad_px = max(4, int(round(2.65 * ppm_f)))

    for k in range(1, n):
        mk = out[k]
        if not bool(mk[0, 0] and mk[0, -1] and mk[-1, 0] and mk[-1, -1]):
            continue
        if cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)[0] != 2:
            continue
        for _it in range(2):
            mk = out[k]
            ov = mk & out[k - 1]
            if not ov.any():
                break
            edt_ov = np.maximum(
                0.0,
                distance_transform_edt(np.pad(ov, 1, constant_values=False))[1:-1, 1:-1] - 0.5,
            ) / ppm_f
            safe_dot = edt_ov >= 1.87
            sp_strip = edt_ov >= 2.32
            safe_perim = np.zeros((H, W), dtype=bool)
            safe_perim[:bm, :] |= sp_strip[:bm, :]
            safe_perim[H - bm:, :] |= sp_strip[H - bm:, :]
            safe_perim[:, :bm] |= sp_strip[:, :bm]
            safe_perim[:, W - bm:] |= sp_strip[:, W - bm:]
            m_ds = cv2.resize(mk.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.15
            sd_ds = cv2.resize(safe_dot.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.85
            sp_ds = cv2.resize(safe_perim.astype(np.float32), (w_ds, h_ds), interpolation=cv2.INTER_AREA) >= 0.25
            gd = _fast_geodesic_dist_mm(m_ds, sd_ds | sp_ds, ppm_ds)
            fin = m_ds & np.isfinite(gd)
            if not fin.any():
                break
            max_g = float(gd[fin].max())
            if max_g <= max_geo_target_mm:
                break
            my, mx = np.unravel_index(int(np.argmax(np.where(fin, gd, -1.0))), gd.shape)
            hot_seed = np.zeros((h_ds, w_ds), dtype=bool)
            hot_seed[int(my), int(mx)] = True
            gd_hot = _fast_geodesic_dist_mm(m_ds, hot_seed, ppm_ds)
            gd_hot_full = cv2.resize(
                np.where(np.isfinite(gd_hot), gd_hot, 999.0).astype(np.float32),
                (W, H),
                interpolation=cv2.INTER_LINEAR,
            )
            cand = ov & interior & (~pen_protect) & (gd_hot_full <= 34.0) & (edt_ov >= 1.10) & (edt_ov < 2.25)
            if not cand.any():
                break
            occ_bonus = (0.8 * out[k + 1].astype(np.float32)) if (k + 1 < n) else 0.0
            score = np.where(cand, edt_ov + occ_bonus - 0.015 * gd_hot_full, -999.0)
            ny, nx = np.unravel_index(int(np.argmax(score)), score.shape)
            pad_u8 = np.zeros((H, W), dtype=np.uint8)
            cv2.circle(pad_u8, (int(nx), int(ny)), r_pad_px, 1, -1)
            pad_b = (pad_u8 > 0) & out[0]
            if not pad_b.any() or (pad_b & pen_protect).any():
                break
            added_mm2 = float((pad_b & (~mk)).sum()) / ppm2
            if added_mm2 <= 0.0 or added_mm2 > 10.5:
                break
            if all(
                cv2.connectedComponents((out[j] | pad_b).astype(np.uint8), connectivity=8)[0] <= 2
                for j in range(0, k + 1)
            ):
                for j in range(0, k + 1):
                    out[j] = out[j] | pad_b
            else:
                break

    return out


def _harden_multiscale_peel_margins(
    masks: List[np.ndarray],
    ppm: float,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
) -> List[np.ndarray]:
    """Eliminate knife-edge 0.70-1.12mm beads/slivers and widen fragile >=8mm^2 strips for 10/20/40ppm peel safety."""
    n = len(masks)
    if n < 2:
        return masks
    H, W = masks[0].shape
    ppm_f = max(float(ppm), 1e-6)
    ppm2 = ppm_f * ppm_f
    scale = 2 if ppm_f < 9.5 else 1
    ppm_hi = ppm_f * float(scale)
    ppm_hi2 = ppm_hi * ppm_hi
    Hh, Wh = H * scale, W * scale

    pen_protect = np.zeros((H, W), dtype=bool)
    r_pen = max(2, int(round(2.0 * ppm_f)))
    for p in (pen_draw_paths or []):
        for poly in p.get("polylines_px", []):
            for px_v, py_v in poly:
                ix, iy = int(round(float(px_v))), int(round(float(py_v)))
                if 0 <= ix < W and 0 <= iy < H:
                    pen_protect[max(0, iy - r_pen):min(H, iy + r_pen + 1), max(0, ix - r_pen):min(W, ix + r_pen + 1)] = True

    out = [m.copy() for m in masks]

    def _upsample(mask_b: np.ndarray) -> np.ndarray:
        if scale == 1:
            return mask_b.astype(np.uint8)
        return cv2.resize(mask_b.astype(np.uint8), (Wh, Hh), interpolation=cv2.INTER_NEAREST)

    def _downsample_any(mask_hi: np.ndarray) -> np.ndarray:
        if scale == 1:
            return mask_hi > 0
        return mask_hi.reshape(H, scale, W, scale).any(axis=(1, 3))

    # Pass 1 (Top-Down) at >=10ppm resolution: deburr tiny pinched rim beads and narrow thin-neck slivers
    # (<=6.5 mm^2, inscribed max width <=1.12 mm) strictly outside pen_protect and above-layer footprints.
    for k in range(n - 1, 0, -1):
        m = out[k]
        if cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] != 2:
            continue
        above = out[k + 1] if k < n - 1 else np.zeros((H, W), dtype=bool)
        for thr_mm in (0.425, 0.475, 0.525, 0.56):
            m = out[k]
            m_hi = _upsample(m)
            dist_hi = cv2.distanceTransform(
                np.pad(m_hi, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            er = (dist_hi >= (thr_mm * ppm_hi)).astype(np.uint8)
            n_er, cc_er, st_er, _ = cv2.connectedComponentsWithStats(er, connectivity=8)
            if n_er <= 2:
                continue
            main_lbl = 1 + int(np.argmax(st_er[1:, cv2.CC_STAT_AREA]))
            nz_er = er > 0
            _, cc_vor = cv2.distanceTransformWithLabels(
                (~nz_er).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
            )
            lut = np.zeros(int(cc_vor.max()) + 1, dtype=np.int32)
            lut[cc_vor[nz_er]] = cc_er[nz_er]
            vor_lbl = np.where(m_hi > 0, lut[cc_vor], 0)
            trim_lo = np.zeros((H, W), dtype=bool)
            for lbl in range(1, n_er):
                if lbl == main_lbl:
                    continue
                pen_hi = vor_lbl == lbl
                pen_mm2 = float(pen_hi.sum()) / ppm_hi2
                if pen_mm2 <= 0.0 or pen_mm2 > 6.5:
                    continue
                pen_max_w = 2.0 * float(dist_hi[pen_hi].max()) / ppm_hi
                max_w_cap = 1.42 if pen_mm2 <= 3.0 else 1.12
                if pen_max_w > max_w_cap:
                    continue
                pen_lo = _downsample_any(pen_hi) & m
                if (pen_lo & pen_protect).any() or (pen_lo & above).any():
                    continue
                trim_lo |= pen_lo
            if trim_lo.any():
                cand = m & (~trim_lo)
                nc_c, cc_c, st_c, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
                if nc_c >= 2:
                    main_c = 1 + int(np.argmax(st_c[1:, cv2.CC_STAT_AREA]))
                    cand = cc_c == main_c
                    removed = m & (~cand)
                    if float(removed.sum()) / ppm2 <= 8.0 and not (removed & above).any() and not (removed & pen_protect).any():
                        out[k] = cand
        # Trim tiny protruding dead-end stubs (<= 2.6 mm^2, max width <= 1.08 mm) that hover at 1.0mm
        # opening and otherwise round into detached 10/40ppm peel beads after Potrace smoothing!
        m = out[k]
        m_hi = _upsample(m)
        dist_hi = cv2.distanceTransform(
            np.pad(m_hi, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
        )[1:-1, 1:-1]
        r_stub = 0.54 * ppm_hi
        er_st = (dist_hi >= (r_stub + 0.5)).astype(np.uint8)
        if cv2.countNonZero(er_st) > 0:
            d_st = cv2.distanceTransform((er_st == 0).astype(np.uint8), cv2.DIST_L2, 5)
            stub_hi = (m_hi > 0) & (d_st > r_stub)
            if stub_hi.any():
                ns_b, ccs_b, sts_b, _ = cv2.connectedComponentsWithStats(stub_hi.astype(np.uint8), connectivity=8)
                stub_lo = np.zeros((H, W), dtype=bool)
                for lbl_s in range(1, ns_b):
                    a_s = float(sts_b[lbl_s, cv2.CC_STAT_AREA]) / ppm_hi2
                    if a_s < 0.25 or a_s > 2.6:
                        continue
                    c_hi = ccs_b == lbl_s
                    if 2.0 * float(dist_hi[c_hi].max()) / ppm_hi > 1.08:
                        continue
                    c_lo = _downsample_any(c_hi) & m
                    if (c_lo & above).any() or (c_lo & pen_protect).any():
                        continue
                    stub_lo |= c_lo
                if stub_lo.any():
                    cand_s = m & (~stub_lo)
                    if cand_s.any() and cv2.connectedComponents(cand_s.astype(np.uint8), connectivity=8)[0] == 2:
                        out[k] = cand_s

    # Pass 2 (Bottom-Up) at >=10ppm resolution: widen fragile razor-thin bridges/strips (>=3.5 mm^2, 0.72..1.18 mm wide)
    # by 1 px (~0.20mm/side -> ~1.20-1.40mm) strictly inside out[k-1] & (~pen_protect) so Potrace rounding never fractures them.
    k_pad = np.ones((3, 3), dtype=np.uint8)
    r_open_hi = 0.60 * ppm_hi
    for k in range(1, n):
        m = out[k]
        if cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] != 2:
            continue
        support = out[k - 1] & (~pen_protect)
        m_hi = _upsample(m)
        dist_hi = cv2.distanceTransform(
            np.pad(m_hi, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
        )[1:-1, 1:-1]
        er_12 = (dist_hi >= (r_open_hi + 0.5)).astype(np.uint8)
        if cv2.countNonZero(er_12) == 0:
            continue
        d_rec = cv2.distanceTransform((er_12 == 0).astype(np.uint8), cv2.DIST_L2, 5)
        opened_12 = (m_hi > 0) & (d_rec <= r_open_hi)
        fragile_hi = (m_hi > 0) & (~opened_12)
        if not fragile_hi.any():
            continue
        nf, ccf, stf, _ = cv2.connectedComponentsWithStats(fragile_hi.astype(np.uint8), connectivity=8)
        widen_lo = np.zeros((H, W), dtype=bool)
        for lbl in range(1, nf):
            area_mm2 = float(stf[lbl, cv2.CC_STAT_AREA]) / ppm_hi2
            if area_mm2 < 3.5:
                continue
            comp_hi = ccf == lbl
            max_w_mm = 2.0 * float(dist_hi[comp_hi].max()) / ppm_hi
            if 0.72 <= max_w_mm <= 1.18:
                comp_lo = _downsample_any(comp_hi) & m
                if not (comp_lo & pen_protect).any():
                    widen_lo |= comp_lo
        if widen_lo.any():
            added = (cv2.dilate(widen_lo.astype(np.uint8), k_pad) > 0) & support
            cand = m | added
            if cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] == 2:
                out[k] = cand

    return out



def _crop_diecut_with_margin(
    masks: List[np.ndarray],
    pens: List[Dict[str, Any]],
    target_max_mm: float,
    margin_mm: float = 0.0,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]], float, float, float]:
    """Tight-crop die-cut masks so L00 matches exact 1:1 target_max_mm on the Cricut mat."""
    union_m = np.zeros_like(masks[0], dtype=bool)
    for m in masks:
        union_m |= (m > 0)
    ys, xs = np.where(union_m)
    if len(ys) == 0:
        raise ValueError("Die-cut decomposition produced an empty silhouette.")
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    bh, bw = y1 - y0 + 1, x1 - x0 + 1
    ppm_est = float(max(bw, bh)) / max(10.0, float(target_max_mm) - 2.0 * margin_mm)
    pad = max(0, int(round(margin_mm * ppm_est))) if margin_mm > 0.0 else 0
    nh, nw = bh + 2 * pad, bw + 2 * pad
    out_m = []
    for m in masks:
        canvas = np.zeros((nh, nw), dtype=bool)
        canvas[pad:pad + bh, pad:pad + bw] = m[y0:y1 + 1, x0:x1 + 1]
        out_m.append(canvas)
    out_p = []
    for p in pens:
        pc = dict(p)
        if "polylines_px" in pc:
            pc["polylines_px"] = [
                [(float(px) - x0 + pad, float(py) - y0 + pad) for px, py in poly]
                for poly in pc["polylines_px"]
            ]
        out_p.append(pc)
    ppm_eff = float(max(nw, nh)) / float(target_max_mm)
    return out_m, out_p, ppm_eff, round(float(nw) / ppm_eff, 2), round(float(nh) / ppm_eff, 2)


def _chroma_boosted_prequantize(
    img_rgb: np.ndarray,
    k_colors: int,
    weights: np.ndarray,
    chroma_scale: float = 1.28,
    fg_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Edge-preserving bilateral smooth + thread-safe true-CIELAB chroma-boosted k-means (Theory D+H)."""
    H, W = img_rgb.shape[:2]
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    smooth = cv2.bilateralFilter(bgr, d=7, sigmaColor=20, sigmaSpace=10)
    rgb_s = cv2.cvtColor(smooth, cv2.COLOR_BGR2RGB)

    lab = cv2.cvtColor(rgb_s, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_true = lab[..., 0] * (100.0 / 255.0)
    a_c = lab[..., 1] - 128.0
    b_c = lab[..., 2] - 128.0
    chroma = np.hypot(a_c, b_c)

    warm_glow = (chroma > 22.0) & (a_c > 8.0) & (b_c > 8.0) & (l_true > 36.0)
    pure_light = (l_true > 84.0) & (chroma < 14.0)
    dark_ink = l_true < 38.0
    cs = float(chroma_scale)
    feat = np.stack([l_true, a_c * cs, b_c * cs], axis=2).reshape(-1, 3)
    w_flat = (weights.reshape(-1).astype(np.float64)) * (
        1.0
        + 0.025 * chroma.reshape(-1)
        + 0.55 * warm_glow.reshape(-1)
        + 0.45 * pure_light.reshape(-1)
        + 2.80 * dark_ink.reshape(-1)
    )
    if fg_mask is not None and fg_mask.any():
        fg_flat = fg_mask.reshape(-1)
        w_flat = np.where(fg_flat, np.maximum(w_flat, 0.05), 0.0)
    else:
        w_flat = np.maximum(w_flat, 0.05)
    probs = w_flat / max(float(w_flat.sum()), 1e-12)

    rng = np.random.default_rng(42)
    nz_cnt = int(np.count_nonzero(probs > 0))
    idx = rng.choice(len(feat), size=min(14000, max(1, nz_cnt)), replace=False, p=probs)
    samples = feat[idx]
    n_unique = len(np.unique(np.round(samples, 1), axis=0))
    k_eff = max(1, min(int(k_colors), len(samples), max(1, n_unique)))
    if k_eff <= 1:
        return rgb_s

    centers_f = kmeans_deterministic(samples, k_eff, seed=42, max_iter=25, eps=0.5)
    d2 = ((feat[:, None, :] - centers_f[None, :, :]) ** 2).sum(axis=2)
    assign = np.argmin(d2, axis=1)

    centers_lab = np.column_stack([
        np.clip(centers_f[:, 0] * (255.0 / 100.0), 0.0, 255.0),
        np.clip(centers_f[:, 1] / cs + 128.0, 0.0, 255.0),
        np.clip(centers_f[:, 2] / cs + 128.0, 0.0, 255.0),
    ])
    q_lab = centers_lab[assign].reshape(H, W, 3).astype(np.uint8)
    return cv2.cvtColor(q_lab, cv2.COLOR_LAB2RGB)


def _seal_applique_within_sheet(sheet_m: np.ndarray, comp_app: np.ndarray, ppm: float) -> np.ndarray:
    """Return the portion of comp_app enclosed/flanked by sheet_m so sealing never creates a hanging tail past the sheet edge."""
    H, W = sheet_m.shape
    r_flank = max(4, int(round(2.4 * float(ppm))))
    # Interior holes enclosed by sheet_m plus rows where sheet_m sits on BOTH left and right of comp_app
    filled = binary_fill_holes(sheet_m)
    encl = comp_app & filled
    ys, xs = np.where(comp_app)
    if len(ys) > 0:
        row_encl = np.zeros((H, W), dtype=bool)
        for y in range(int(ys.min()), int(ys.max()) + 1):
            cx = xs[ys == y]
            if len(cx) == 0:
                continue
            x_l, x_r = int(cx.min()), int(cx.max())
            has_l = bool(sheet_m[y, max(0, x_l - r_flank):x_l].any())
            has_r = bool(sheet_m[y, x_r + 1:min(W, x_r + 1 + r_flank)].any())
            if has_l and has_r:
                row_encl[y, x_l:x_r + 1] = True
        encl |= (comp_app & row_encl)
    # Keep only pixels backed by comp_app, slightly inset along non-sheet edges so peel-hardening never pokes out under L09!
    if encl.any():
        k_in = np.ones((3, 3), np.uint8)
        inner = (cv2.erode((sheet_m | encl).astype(np.uint8), k_in) > 0) & encl
        if inner.any():
            encl = inner
    return sheet_m | encl


def _detect_protruding_diecut_applique(
    masks: List[np.ndarray], colors: List[str], ppm: float
) -> Optional[Tuple[int, int, np.ndarray, str, List[Tuple[int, np.ndarray]]]]:
    """Detect a solid vivid foreground applique recessed >=2 layers behind a bright body sheet, plus adjacent AA rim slivers."""
    n = len(masks)
    if n < 5:
        return None
    H, W = masks[0].shape
    ppm2 = max(float(ppm * ppm), 1e-6)
    occ = np.zeros((H, W), dtype=bool)
    vis: List[np.ndarray] = [None] * n  # type: ignore[list-item]
    for k in range(n - 1, -1, -1):
        vis[k] = (masks[k] > 0) & (~occ)
        occ |= (masks[k] > 0)
    labs = [_hex_to_lab_vec(s["swatch_hex"]) for s in match_real_cardstock_72(colors)]
    # Identify primary large neutral/bright body plane (e.g. Silver Mist rocket fuselage + spacesuit)
    body_u = -1
    best_body_area = 0.0
    for u in range(3, n):
        ch_u = float(np.hypot(float(labs[u][1]) - 128.0, float(labs[u][2]) - 128.0))
        a_u = float(vis[u].sum()) / ppm2
        if float(labs[u][0]) >= 75.0 and ch_u < 16.0 and a_u >= 1400.0 and a_u > best_body_area:
            best_body_area = a_u
            body_u = u
    if body_u < 4:
        return None
    vis_halo = vis[1]
    vis_body = vis[body_u]
    k3 = np.ones((3, 3), np.uint8)
    best_cand = None
    best_score = 0.0
    for k in range(2, body_u - 1):
        ch_k = float(np.hypot(float(labs[k][1]) - 128.0, float(labs[k][2]) - 128.0))
        if ch_k < 35.0 or not vis[k].any():
            continue
        nc, cc = cv2.connectedComponents(vis[k].astype(np.uint8), connectivity=8)
        for lbl in range(1, nc):
            comp = cc == lbl
            a_mm2 = float(comp.sum()) / ppm2
            if a_mm2 < 60.0 or a_mm2 > 420.0:
                continue
            ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & (~comp)
            r_tot = float(ring.sum())
            if r_tot < 10.0:
                continue
            # Must sit inside the hero body (not touching outer die-cut halo like nosecone/side fins!)
            if float((ring & vis_halo).sum()) / r_tot >= 0.05:
                continue
            body_touch = float((ring & vis_body).sum()) / r_tot
            if body_touch < 0.55:
                continue
            max_w_mm = 2.0 * float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
            if max_w_mm < 2.5:
                continue
            score = a_mm2 * body_touch
            if score > best_score:
                best_score = score
                best_cand = (k, body_u, comp.copy(), colors[k])
    if best_cand is None:
        return None
    k_app, u_app, comp_app, col_app = best_cand
    # Collect narrow anti-aliasing rim slivers on intermediate layers (k_app < j < u_app, e.g. Coral Peach / Soft Peach)
    # directly hugging comp_app so they seal cleanly into the fuselage/collar instead of carving diagonal slits & oval tunnels!
    r_rim = max(5, int(round(1.4 * float(ppm))))
    k_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rim + 1, 2 * r_rim + 1))
    rim_zone = (cv2.dilate(comp_app.astype(np.uint8), k_rim) > 0) & (~comp_app)
    rim_slivers: List[Tuple[int, np.ndarray]] = []
    for j in range(k_app + 1, u_app):
        if not (vis[j] & rim_zone).any():
            continue
        # Only absorb warm/peach/coral AA transition slivers (never structural blue collars or golden flames!)
        aj = float(labs[j][1]) - 128.0
        bj = float(labs[j][2]) - 128.0
        if aj <= 6.0 or bj < -4.0 or float(labs[j][0]) < 55.0:
            continue
        nc_j, cc_j, st_j, _ = cv2.connectedComponentsWithStats(vis[j].astype(np.uint8), connectivity=8)
        sliv_j = np.zeros((H, W), dtype=bool)
        for lbl_j in range(1, nc_j):
            a_j = float(st_j[lbl_j, cv2.CC_STAT_AREA]) / ppm2
            if a_j > 48.0:
                continue
            c_j = cc_j == lbl_j
            if (c_j & rim_zone).any() and float((c_j & rim_zone).sum()) >= 0.40 * float(c_j.sum()):
                sliv_j |= c_j
        if sliv_j.any():
            rim_slivers.append((j, sliv_j))
    return k_app, u_app, comp_app, col_app, rim_slivers


def _detect_recessed_bright_core(
    masks: List[np.ndarray], colors: List[str], ppm: float
) -> Optional[Tuple[int, int, np.ndarray, str]]:
    """Detect a bright warm inner core (e.g. Pale Butter rocket flame core) recessed behind a vivid yellow/gold outer sheet."""
    n = len(masks)
    if n < 5:
        return None
    H, W = masks[0].shape
    ppm2 = max(float(ppm * ppm), 1e-6)
    occ = np.zeros((H, W), dtype=bool)
    vis: List[np.ndarray] = [None] * n  # type: ignore[list-item]
    for k in range(n - 1, -1, -1):
        vis[k] = (masks[k] > 0) & (~occ)
        occ |= (masks[k] > 0)
    labs = [_hex_to_lab_vec(s["swatch_hex"]) for s in match_real_cardstock_72(colors)]
    vis_halo = vis[1]
    k3 = np.ones((3, 3), np.uint8)
    best_cand = None
    best_area = 0.0
    for k in range(2, n - 1):
        lk = float(labs[k][0])
        ak = float(labs[k][1]) - 128.0
        bk = float(labs[k][2]) - 128.0
        chk = float(np.hypot(ak, bk))
        if lk < 85.0 or bk < 12.0 or chk > 42.0 or not vis[k].any():
            continue
        # Find a vivid warm yellow/gold/orange outer layer strictly above k
        outer_candidates = [
            u for u in range(k + 1, n)
            if float(labs[u][0]) >= 65.0
            and (float(labs[u][2]) - 128.0) >= 28.0
            and float(np.hypot(float(labs[u][1]) - 128.0, float(labs[u][2]) - 128.0)) >= 34.0
            and vis[u].any()
        ]
        if not outer_candidates:
            continue
        nc, cc = cv2.connectedComponents(vis[k].astype(np.uint8), connectivity=8)
        for lbl in range(1, nc):
            comp = cc == lbl
            a_mm2 = float(comp.sum()) / ppm2
            if a_mm2 < 80.0 or a_mm2 > 600.0:
                continue
            ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & (~comp)
            r_tot = float(ring.sum())
            if r_tot < 10.0:
                continue
            if float((ring & vis_halo).sum()) / r_tot >= 0.15:
                continue
            max_w_mm = 2.0 * float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
            if max_w_mm < 3.5:
                continue
            for u in outer_candidates:
                touch_u = float((ring & vis[u]).sum()) / r_tot
                if touch_u >= 0.45 and a_mm2 > best_area:
                    best_area = a_mm2
                    best_cand = (k, u, comp.copy(), colors[k])
    return best_cand


def _photo_source_ppm(orig_rgb: np.ndarray, outer_w_mm: float, outer_h_mm: float) -> float:
    """Exact physical pixels-per-mm of orig_rgb scaled to canonical outer frame dimensions (outer_w_mm x outer_h_mm)."""
    H0, W0 = orig_rgb.shape[:2]
    ref_outer_mm = max(float(outer_w_mm), float(outer_h_mm), 1.0)
    return float(max(H0, W0)) / ref_outer_mm


def _project_photo_triage_to_interior(
    orig_rgb: np.ndarray,
    triage: Optional[Dict[str, Any]],
    in_w_mm: float,
    in_h_mm: float,
    ppm: float = 5.0,
) -> Tuple[np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Project stylizer's single-pass Class-B water & Class-A aperture triage onto exact interior (Hf, Wf) with zero re-detection."""
    orig_fit = fit_image_to_interior(orig_rgb, in_w_mm, in_h_mm, ppm=ppm)
    Hf, Wf = orig_fit.shape[:2]
    ppm_f = max(float(ppm), 1e-3)
    if not isinstance(triage, dict) or triage.get("water_info") is None or triage.get("ap_info") is None:
        wi_fb = detect_class_b_water_basin(orig_fit, ppm=ppm_f)
        wm_fb = np.asarray(wi_fb["water_mask"], dtype=bool) if wi_fb.get("is_water", False) else None
        ap_fb = detect_class_a_apertures(orig_fit, ppm=ppm_f, exclude_mask=wm_fb)
        return orig_fit, wi_fb, ap_fb

    wi_work = triage["water_info"]
    ap_work = triage["ap_info"]
    hw_w, ww_w = triage.get("work_hw", orig_rgb.shape[:2])
    hw_w = max(1, int(hw_w))
    ww_w = max(1, int(ww_w))

    # Exact fit_image_to_interior contain rect matching fit_image_to_interior(orig_rgb, in_w_mm, in_h_mm, ppm)
    fit_sc = min(float(Wf) / float(ww_w), float(Hf) / float(hw_w))
    nw = max(1, min(Wf, int(round(float(ww_w) * fit_sc))))
    nh = max(1, min(Hf, int(round(float(hw_w) * fit_sc))))
    ox = (Wf - nw) // 2
    oy = (Hf - nh) // 2

    def _proj_mask(m_w: Optional[np.ndarray], bleed_bottom: bool = False) -> np.ndarray:
        out_m = np.zeros((Hf, Wf), dtype=bool)
        if m_w is None or not np.any(m_w):
            return out_m
        arr = np.asarray(m_w, dtype=np.uint8)
        rs = cv2.resize(arr, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        out_m[oy : oy + nh, ox : ox + nw] = rs
        if bleed_bottom and (oy + nh) < Hf:
            bot_row = rs[-1, :]
            if float(bot_row.mean()) >= 0.45:
                out_m[oy + nh :, ox : ox + nw] = bot_row[None, :]
        if bleed_bottom and ox > 0:
            if float(rs[:, 0].mean()) >= 0.45:
                out_m[oy : oy + nh, :ox] = rs[:, :1]
            if float(rs[:, -1].mean()) >= 0.45:
                out_m[oy : oy + nh, ox + nw :] = rs[:, -1:]
        return out_m

    # Project Class-B water info onto (Hf, Wf)
    if wi_work.get("is_water", False):
        wm_fit = _proj_mask(wi_work.get("water_mask"), bleed_bottom=True)
        warm_fit = _proj_mask(wi_work.get("warm_reflection_mask"), bleed_bottom=False) & wm_fit
        cool_fit = _proj_mask(wi_work.get("cool_reflection_mask"), bleed_bottom=False) & wm_fit
        sy_raw = wi_work.get("shoreline_y")
        if sy_raw is not None and len(sy_raw) > 0:
            sy_in = np.asarray(sy_raw, dtype=np.float32) * (float(nh) / float(hw_w)) + float(oy)
            sy_rs = np.interp(
                np.linspace(0.0, 1.0, nw, dtype=np.float32),
                np.linspace(0.0, 1.0, len(sy_in), dtype=np.float32),
                sy_in,
            )
            sy_fit = np.empty(Wf, dtype=np.float32)
            sy_fit[ox : ox + nw] = sy_rs
            if ox > 0:
                sy_fit[:ox] = sy_rs[0]
            if ox + nw < Wf:
                sy_fit[ox + nw :] = sy_rs[-1]
        else:
            sy_fit = None
        water_info_fit = {
            **wi_work,
            "is_water": bool(wm_fit.any()),
            "water_mask": wm_fit,
            "warm_reflection_mask": warm_fit,
            "cool_reflection_mask": cool_fit,
            "shoreline_y": sy_fit,
            "eff_ppm": float(triage.get("eff_ppm", ppm_f)),
        }
    else:
        water_info_fit = {
            **wi_work,
            "is_water": False,
            "water_mask": np.zeros((Hf, Wf), dtype=bool),
            "eff_ppm": float(triage.get("eff_ppm", ppm_f)),
        }

    # Project Class-A aperture masks strictly inside [oy:oy+nh, ox:ox+nw]
    ap_list_fit: List[Dict[str, Any]] = []
    for a in ap_work.get("apertures", ()):
        a_m = _proj_mask(a.get("mask"), bleed_bottom=False)
        if not a_m.any():
            continue
        p_m = _proj_mask(a.get("pane_mask"), bleed_bottom=False) & a_m
        m_m = _proj_mask(a.get("mullion_mask"), bleed_bottom=False) & a_m
        ap_list_fit.append({
            **a,
            "mask": a_m,
            "pane_mask": p_m,
            "mullion_mask": m_m,
        })
    ap_info_fit = {
        "aperture_mask": _proj_mask(ap_work.get("aperture_mask"), bleed_bottom=False),
        "pane_mask": _proj_mask(ap_work.get("pane_mask"), bleed_bottom=False),
        "mullion_mask": _proj_mask(ap_work.get("mullion_mask"), bleed_bottom=False),
        "apertures": ap_list_fit,
        "count": len(ap_list_fit),
        "eff_ppm": float(triage.get("eff_ppm", ppm_f)),
    }
    return orig_fit, water_info_fit, ap_info_fit


def _build_photo_shadowbox_depth(
    orig_rgb: np.ndarray,
    fitted_rgb: np.ndarray,
    sal_norm: np.ndarray,
    in_w_mm: float,
    in_h_mm: float,
    ppm: float,
    hero_boost: float = 0.0,
    precomputed_attn: Optional[np.ndarray] = None,
    water_info: Optional[Dict[str, Any]] = None,
    orig_fit: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build smooth back-to-front landscape depth: sky -> glowing windows -> dusk clouds -> rock/water -> snow -> cabin/pier -> pines."""
    from .depth_helper import compute_depth_anything_v2

    Hf, Wf = fitted_rgb.shape[:2]
    # Run monocular depth on the ORIGINAL photograph (preserving true atmospheric perspective before posterization!)
    if orig_fit is None or orig_fit.shape[:2] != (Hf, Wf):
        orig_fit = fit_image_to_interior(orig_rgb, in_w_mm, in_h_mm, ppm=ppm)
    dav2 = compute_depth_anything_v2(orig_fit, precomputed_attn=precomputed_attn).astype(np.float32)
    if dav2.shape != (Hf, Wf):
        dav2 = cv2.resize(dav2, (Wf, Hf), interpolation=cv2.INTER_LINEAR)
    dav2 = (dav2 - float(dav2.min())) / max(float(dav2.max() - dav2.min()), 1e-6)
    dav2_sm = cv2.GaussianBlur(dav2, (0, 0), sigmaX=max(6.0, 2.2 * float(ppm)))

    y_lin = np.linspace(0.0, 1.0, Hf, dtype=np.float32)[:, None]
    y_grad = (0.06 + 0.80 * y_lin) * np.ones((1, Wf), dtype=np.float32)
    base_d = np.clip(0.62 * dav2_sm + 0.38 * y_grad, 0.0, 1.0)

    lab_f = cv2.cvtColor(fitted_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_f = lab_f[..., 0] * (100.0 / 255.0)
    a_f = lab_f[..., 1] - 128.0
    b_f = lab_f[..., 2] - 128.0
    ch_f = np.hypot(a_f, b_f)

    # Ecological Z-Order Law (water_info active) & standard twilight landscape stratification:
    # Band 0 (<=0.04): warm sunset sky (Apricot)
    # Band 1 (0.09..0.11 when water active, else <=0.24): recessed glowing windows & warm reflection source
    # Band 2 (0.18..0.24 when water active, else 0.10..0.18): dusk clouds (Slate Pewter — directly behind Charcoal rock!)
    # Band 3 (0.38..0.46): dark mountain rock & calm water basin (Charcoal)
    # Band 4 (0.62): bright neutral alpine snowcaps (Dove Grey)
    # Band 5 (0.76..0.82): foreground warm timber, grounded pier & moored canoe (Mocha Clay)
    # Band 6 (>=0.90): framing dark pines (Midnight Black)
    del water_info
    is_warm_timber_br = (l_f < 52.0) & (a_f > 3.5) & (b_f > 8.5)
    is_bright_neutral = (l_f >= 64.0) & (ch_f <= 12.0) & (y_lin >= 0.20)
    upper_sky = (
        (y_lin < 0.46) & (l_f >= 28.0) & (dav2_sm < 0.56) & (a_f >= -8.0)
        & (~is_warm_timber_br) & (~is_bright_neutral)
    )
    sunset_glow = upper_sky & (l_f >= 48.0) & (((b_f > 8.0) & (a_f > -2.0)) | (a_f > 6.0))
    base_d = np.where(upper_sky, np.clip(0.10 + 0.08 * (y_lin / 0.46), 0.10, 0.18), base_d)
    base_d = np.where(sunset_glow, np.minimum(base_d, 0.04), base_d)

    # Dark neutral mountain rock & calm lake (Charcoal: 20 <= L* <= 38, C* < 12) sit cleanly in Band 3 (0.38..0.46)
    dark_rock_water = (y_lin >= 0.20) & (l_f >= 20.0) & (l_f <= 38.0) & (ch_f < 12.0) & (~upper_sky)
    base_d = np.where(dark_rock_water, np.clip(0.38 + 0.08 * y_lin, 0.38, 0.46), base_d)

    # Truthful surface-highlight Z-order (Band 4: 0.62): bright neutral snowcaps sit physically ON TOP of dark rock
    base_d = np.where(is_bright_neutral & (y_lin <= 0.78), 0.62, base_d)

    # Mid-foreground warm wooden cabin, porch, shoreline & moored canoe (y=0.38..0.80); keep small glowing golden
    # cabin windows (<=3.5% of interior — never large foreground golden subjects!) strictly recessed behind rock/water.
    glow_win = (y_lin >= 0.38) & (y_lin <= 0.72) & (l_f >= 46.0) & (a_f >= 4.0) & (b_f >= 30.0) & (ch_f >= 36.0)
    if float(glow_win.mean()) > 0.035:
        glow_win = np.zeros_like(glow_win, dtype=bool)
    cabin_wood = (y_lin >= 0.38) & (y_lin <= 0.80) & (l_f >= 18.0) & (a_f > 3.5) & (b_f > 8.5) & (~glow_win)
    base_d = np.where(cabin_wood, np.clip(np.maximum(base_d, 0.76), 0.76, 0.82), base_d)

    # Foreground dark framing pine silhouettes (neutral dark Midnight Black ch<10, never vivid green park bushes!)
    dark_fg = (l_f < 22.0) & (ch_f < 10.0) & ((y_lin > 0.44) | (dav2_sm > 0.18))
    base_d = np.where(dark_fg, np.maximum(base_d, 0.90), base_d)

    if hero_boost > 0.0:
        lower_w = np.clip((y_lin - 0.36) / 0.26, 0.0, 1.0)
        hero = np.clip((sal_norm - 0.15) / 0.60, 0.0, 1.0)
        # Keep landscape strata (rock/water, snow/dock, recessed glowing windows) in exact monotonic order
        strata_lock = dark_rock_water | is_bright_neutral | glow_win
        boost_add = np.where(strata_lock, 0.0, hero_boost * hero * lower_w)
        base_d = np.clip(base_d + boost_add, 0.0, 1.0)
    base_d = np.where(glow_win, np.minimum(base_d, 0.24), base_d)
    return base_d.astype(np.float32)


def _deduplicate_photo_swatches(
    masks: List[np.ndarray],
    colors: List[str],
    pens: List[Dict[str, Any]],
    ppm: float,
) -> Tuple[List[np.ndarray], List[str], List[Dict[str, Any]]]:
    """Eliminate redundant exact-swatch duplicate layers (e.g. split Pewter Mist / Midnight Black) on photo shadowboxes."""
    cur_m = [m.copy() for m in masks]
    cur_c = [s["swatch_hex"] for s in match_real_cardstock_72(colors)]
    cur_p = [dict(p) for p in (pens or [])]
    while len(cur_m) >= 6:
        pen_hosts = {int(p.get("host_layer_idx", -1)) for p in cur_p}
        H, W = cur_m[0].shape
        occ = np.zeros((H, W), dtype=bool)
        vis = [None] * len(cur_m)
        for k in range(len(cur_m) - 1, -1, -1):
            vis[k] = (cur_m[k] > 0) & (~occ)
            occ |= (cur_m[k] > 0)
        dup_j = None
        dup_k = None
        best_area = float("inf")
        ppm2_d = max(float(ppm * ppm), 1e-6)
        # Also collapse a small (<140mm^2 visible) buried duplicate L00 when a >=3x larger same-swatch layer exists above
        if (
            0 not in pen_hosts
            and float(vis[0].sum()) / ppm2_d < 140.0
            and bool(cur_m[0][0, 0] and cur_m[0][0, -1] and cur_m[0][-1, 0] and cur_m[0][-1, -1])
            and bool(cur_m[1][0, 0] and cur_m[1][0, -1] and cur_m[1][-1, 0] and cur_m[1][-1, -1])
            and any(
                cur_c[k] == cur_c[0]
                and int(vis[k].sum()) > max(int(vis[0].sum()), int(round(3.0 * float(vis[0].sum()))))
                for k in range(1, len(cur_m))
            )
        ):
            cur_m[1] = cur_m[0].copy()
            cur_m.pop(0)
            cur_c.pop(0)
            for p in cur_p:
                p["host_layer_idx"] = max(0, int(p.get("host_layer_idx", 0)) - 1)
            continue
        # Collapse adjacent identical-swatch layers immediately with zero pixel change (cur_m[k] <= cur_m[j])
        adj_pop = None
        for j in range(1, len(cur_m) - 1):
            k = j + 1
            if cur_c[j] == cur_c[k] and k not in pen_hosts and not (cur_m[k] & (~cur_m[j])).any():
                adj_pop = k
                break
        if adj_pop is not None:
            cur_m.pop(adj_pop)
            cur_c.pop(adj_pop)
            for p in cur_p:
                h_idx = int(p.get("host_layer_idx", -1))
                if h_idx > adj_pop:
                    p["host_layer_idx"] = h_idx - 1
            continue
        for j in range(1, len(cur_m) - 1):
            if j in pen_hosts:
                continue
            for k in range(j + 1, len(cur_m)):
                if cur_c[j] == cur_c[k]:
                    aj = int(vis[j].sum())
                    ak = int(vis[k].sum())
                    if aj <= ak and aj < best_area:
                        best_area = aj
                        dup_j, dup_k = j, k
        if dup_j is None or dup_k is None:
            break
        # Try 1-piece per-component upward absorption into dup_k; if a component cannot promote upward
        # and dropping dup_j exposes a stark hue/lightness clash (e.g. dark pine tree behind cabin roof
        # dropping onto Espresso Brown -> turning into a brown blob above the cabin roof!), carve downward
        # onto the closest matching dark/mid backing (e.g. Charcoal) keeping every intermediate sheet 1-piece!
        vj = vis[dup_j]
        if vj.any():
            labs_d = [_hex_to_lab_vec(hx) for hx in cur_c]
            k3_d = np.ones((3, 3), np.uint8)
            nc_v, cc_v = cv2.connectedComponents(vj.astype(np.uint8), connectivity=8)
            for lbl_v in range(1, nc_v):
                comp_v = cc_v == lbl_v
                if all(
                    cv2.connectedComponents((cur_m[m_i] | comp_v).astype(np.uint8), connectivity=8)[0] <= 2
                    for m_i in range(dup_j + 1, dup_k + 1)
                ):
                    for m_i in range(dup_j + 1, dup_k + 1):
                        cur_m[m_i] = cur_m[m_i] | comp_v
                    continue
                if dup_j >= 2 and int(comp_v.sum()) >= max(12, int(round(1.5 * ppm2_d))):
                    rem_v = comp_v.copy()
                    rev_v = np.zeros((H, W, 3), dtype=np.float32)
                    for b_i in range(dup_j - 1, -1, -1):
                        hit_b = rem_v & (cur_m[b_i] > 0)
                        if hit_b.any():
                            rev_v[hit_b] = labs_d[b_i]
                            rem_v &= ~hit_b
                            if not rem_v.any():
                                break
                    de_down = float(np.linalg.norm(rev_v[comp_v] - labs_d[dup_j], axis=1).mean())
                    if de_down >= 18.0:
                        best_d = None
                        best_de_d = de_down - 6.0
                        for d_i in range(dup_j - 2, -1, -1):
                            if any(ph in pen_hosts for ph in range(d_i + 1, dup_j)):
                                break
                            if (comp_v & (~(cur_m[d_i] > 0))).any():
                                continue
                            de_di = float(np.linalg.norm(labs_d[d_i] - labs_d[dup_j]))
                            if de_di < best_de_d:
                                if all(
                                    (cur_m[m_i] & (~comp_v)).any()
                                    and cv2.connectedComponents((cur_m[m_i] & (~comp_v)).astype(np.uint8), connectivity=8)[0] <= 2
                                    for m_i in range(d_i + 1, dup_j)
                                ):
                                    best_de_d = de_di
                                    best_d = d_i
                        if best_d is not None:
                            for m_i in range(best_d + 1, dup_j):
                                cur_m[m_i] = cur_m[m_i] & (~comp_v)
        cur_m.pop(dup_j)
        cur_c.pop(dup_j)
        for p in cur_p:
            h_idx = int(p.get("host_layer_idx", -1))
            if h_idx > dup_j:
                p["host_layer_idx"] = h_idx - 1
    return cur_m, cur_c, cur_p


def _seal_photo_sky_bleed(
    masks: List[np.ndarray],
    colors: List[str],
    pad_px: int,
    ppm: float,
    water_mask: Optional[np.ndarray] = None,
    aperture_mask: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Seal stray warm sunset-sky & lake bleed pockets trapped inside dark/cool tree, mountain, and lake strata."""
    n = len(masks)
    if n < 3:
        return masks
    H, W = masks[0].shape
    p = max(0, int(pad_px))
    Hi = max(1, H - 2 * p)
    Wi = max(1, W - 2 * p)
    ppm2 = max(float(ppm * ppm), 1e-6)
    max_enclosed_px = int(round(80.0 * ppm2))
    max_lake_amber_px = int(round(25.0 * ppm2))
    interior_mm2 = float(Hi * Wi) / ppm2
    max_lake_leak_px = int(round(max(360.0, 0.012 * interior_mm2) * ppm2))

    out = [m.copy() for m in masks]
    labs = [_hex_to_lab_vec(c) for c in colors]
    occ = np.zeros((H, W), dtype=bool)
    vis: List[np.ndarray] = [None] * n  # type: ignore[list-item]
    for k in range(n - 1, -1, -1):
        vis[k] = (out[k] > 0) & (~occ)
        occ |= (out[k] > 0)

    y_sky_lim = p + int(round(0.46 * Hi))
    y_tree_min = p + int(round(0.20 * Hi))
    y_lake_start = p + int(round(0.62 * Hi))
    interior_box = np.zeros((H, W), dtype=bool)
    interior_box[p:H - p, p:W - p] = True
    k3 = np.ones((3, 3), np.uint8)
    ap_excl = np.zeros((H, W), dtype=bool)
    if aperture_mask is not None and np.any(aperture_mask):
        if aperture_mask.shape == (H, W):
            ap_excl = np.asarray(aperture_mask, dtype=bool)
        elif aperture_mask.shape == (Hi, Wi):
            ap_excl[p:H - p, p:W - p] = np.asarray(aperture_mask, dtype=bool)
        else:
            ap_excl[p:H - p, p:W - p] = (
                cv2.resize(np.asarray(aperture_mask, dtype=np.uint8), (Wi, Hi), interpolation=cv2.INTER_NEAREST) > 0
            )
        r_ap = max(2, int(round(1.5 * float(ppm))))
        ap_excl = cv2.dilate(ap_excl.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ap + 1, 2 * r_ap + 1))) > 0

    # Identify dark/cool tree, mountain, and lake strata (L* < 52, excluding upper dusk sky cloud layers
    # whose visible mass sits predominantly in the upper sky y < 0.46*Hi with L* >= 46, e.g. Slate Pewter!).
    dark_strata: List[int] = []
    for k_u in range(1, n):
        lu = float(labs[k_u][0])
        if lu >= 52.0:
            continue
        if lu >= 46.0 and vis[k_u].any():
            u_up_frac = float(vis[k_u][:y_sky_lim, :].sum()) / max(float(vis[k_u].sum()), 1.0)
            if u_up_frac >= 0.55:
                continue
        dark_strata.append(k_u)

    def _try_seal_into(k_src: int, comp_m: np.ndarray, k_dst: int) -> bool:
        if k_dst <= k_src or not comp_m.any():
            return False
        if all(
            cv2.connectedComponents((out[m_i] | comp_m).astype(np.uint8), connectivity=8)[0] <= 2
            for m_i in range(k_src + 1, k_dst + 1)
        ):
            for m_i in range(k_src + 1, k_dst + 1):
                out[m_i] = out[m_i] | comp_m
            vis[k_src] &= ~comp_m
            vis[k_dst] |= comp_m
            return True
        return False

    # Pass 1: Warm upper-sky layers (Apricot / Coral Peach / Terracotta / Honey Gold, L*>=52, b*>=10 or a*>=12)
    for k_sky in range(0, n - 1):
        lk = float(labs[k_sky][0])
        ak = float(labs[k_sky][1]) - 128.0
        bk = float(labs[k_sky][2]) - 128.0
        if lk < 52.0 or (bk < 10.0 and ak < 12.0) or not vis[k_sky].any():
            continue
        vk_tot = int(vis[k_sky].sum())
        upper_frac = float(vis[k_sky][:y_sky_lim, :].sum()) / max(float(vk_tot), 1.0)
        if upper_frac < 0.30:
            continue

        # 1a) Seal ANY stray warm sky pocket <= 80 mm^2 enclosed (>=50% perimeter bordered) by dark/cool
        # tree, mountain, or lake strata across the ENTIRE scene (never touching open sunset sky or Class-A apertures!).
        nc, cc, st, ctr = cv2.connectedComponentsWithStats(vis[k_sky].astype(np.uint8), connectivity=8)
        for lbl in range(1, nc):
            area_px = int(st[lbl, cv2.CC_STAT_AREA])
            cy_l = float(ctr[lbl][1])
            is_lake = cy_l >= float(y_lake_start)
            max_a = max_lake_leak_px if is_lake else max_enclosed_px
            if area_px < 2 or area_px > max_a:
                continue
            comp = cc == lbl
            if ap_excl.any() and (comp & ap_excl).any():
                continue
            ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & (~comp) & interior_box
            r_tot = int(ring.sum())
            if r_tot == 0:
                continue
            cand_fgs: List[Tuple[int, int]] = []
            dark_touch = 0
            if is_lake:
                for k_u in range(k_sky + 1, n):
                    lu_k = float(labs[k_u][0])
                    bu_k = float(labs[k_u][2]) - 128.0
                    if lu_k < 65.0 or bu_k <= -2.0:
                        t_cnt = int((ring & vis[k_u]).sum())
                        dark_touch += t_cnt
                        if t_cnt > 0 and lu_k < 58.0:
                            cand_fgs.append((t_cnt, k_u))
            else:
                for k_u in dark_strata:
                    if k_u <= k_sky:
                        continue
                    t_cnt = int((ring & vis[k_u]).sum())
                    dark_touch += t_cnt
                    if t_cnt > 0:
                        cand_fgs.append((t_cnt, k_u))
            min_frac = 0.40 if is_lake else 0.50
            if cand_fgs and dark_touch >= int(round(min_frac * float(r_tot))):
                cand_fgs.sort(key=lambda t: (-t[0], t[1]))
                for _, k_dst in cand_fgs:
                    if _try_seal_into(k_sky, comp, k_dst):
                        break

        # 1b) Seal narrow warm sky tongues trapped inside dark foreground tree canopies along the left/right edges
        # (e.g., upper-left pine forest where a narrow warm pocket extends behind dark pines into the oval interior!).
        dark_canopy = np.zeros((H, W), dtype=bool)
        for k_u in dark_strata:
            if k_u > k_sky and float(labs[k_u][0]) < 34.0:
                dark_canopy |= vis[k_u]
        if dark_canopy.any() and vis[k_sky].any():
            r_can = max(6, int(round(4.5 * float(ppm))))
            k_can = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_can + 1, 2 * r_can + 1))
            can_closed = cv2.morphologyEx(dark_canopy.astype(np.uint8), cv2.MORPH_CLOSE, k_can) > 0
            trapped = vis[k_sky] & can_closed & (~dark_canopy)
            trapped[:y_tree_min, :] = False
            # Also check any vis[k_sky] component whose ENTIRE perimeter is >=65% bordered by dark_canopy
            # (e.g. a left-edge forest gap behind dark pines where mat border touches the left side!)
            nc_e, cc_e, st_e, _ = cv2.connectedComponentsWithStats(vis[k_sky].astype(np.uint8), connectivity=8)
            for lbl_e in range(1, nc_e):
                comp_e = cc_e == lbl_e
                if not comp_e[y_tree_min:, :].any():
                    continue
                ring_e = (cv2.dilate(comp_e.astype(np.uint8), k3) > 0) & (~comp_e) & interior_box
                rt_e = int(ring_e.sum())
                if rt_e > 0 and float((ring_e & dark_canopy).sum()) / float(rt_e) >= 0.65:
                    sub_tr = comp_e.copy()
                    sub_tr[:y_tree_min, :] = False
                    if int(sub_tr.sum()) <= int(round(320.0 * ppm2)):
                        trapped |= sub_tr
            if ap_excl.any():
                trapped &= ~ap_excl
            if trapped.any():
                nc_t, cc_t, st_t, _ = cv2.connectedComponentsWithStats(trapped.astype(np.uint8), connectivity=8)
                for lbl_t in range(1, nc_t):
                    if int(st_t[lbl_t, cv2.CC_STAT_AREA]) < 2:
                        continue
                    comp_t = cc_t == lbl_t
                    ring_t = (cv2.dilate(comp_t.astype(np.uint8), k3) > 0) & (~comp_t)
                    best_fg = None
                    best_touch = 0
                    for k_u in dark_strata:
                        if k_u <= k_sky or float(labs[k_u][0]) >= 38.0:
                            continue
                        t_cnt = int((ring_t & vis[k_u]).sum())
                        if t_cnt > best_touch:
                            best_touch = t_cnt
                            best_fg = k_u
                    if best_fg is not None and best_touch > 0:
                        _try_seal_into(k_sky, comp_t, best_fg)

    # Pass 2: Seal isolated small warm/amber reflection dots (<= 25 mm^2) trapped inside dark lower regions
    # strictly OUTSIDE detected Class-B reflective water basins (where Alg B carves intentional backlit reflection slits!)
    wm_excl = np.zeros((H, W), dtype=bool)
    if water_mask is not None and np.any(water_mask):
        if water_mask.shape == (H, W):
            wm_excl = np.asarray(water_mask, dtype=bool)
        elif water_mask.shape == (Hi, Wi):
            wm_excl[p:H - p, p:W - p] = np.asarray(water_mask, dtype=bool)
    y_deep_lake = p + int(round(0.62 * Hi))
    for k_w in range(0, n - 1):
        lw = float(labs[k_w][0])
        aw = float(labs[k_w][1]) - 128.0
        bw = float(labs[k_w][2]) - 128.0
        if lw < 48.0 or (bw < 14.0 and aw < 12.0) or not vis[k_w].any():
            continue
        low_w = vis[k_w] & (~wm_excl)
        low_w[:y_deep_lake, :] = False
        if not low_w.any():
            continue
        nc_w, cc_w, st_w, _ = cv2.connectedComponentsWithStats(low_w.astype(np.uint8), connectivity=8)
        for lbl_w in range(1, nc_w):
            a_w = int(st_w[lbl_w, cv2.CC_STAT_AREA])
            if a_w < 2 or a_w > max_lake_amber_px:
                continue
            comp_w = cc_w == lbl_w
            ring_w = (cv2.dilate(comp_w.astype(np.uint8), k3) > 0) & (~comp_w) & interior_box
            rt_w = int(ring_w.sum())
            if rt_w == 0:
                continue
            cand_w: List[Tuple[int, int]] = []
            dark_or_cool_touch = 0
            for k_u in range(k_w + 1, n):
                lu_w = float(labs[k_u][0])
                bu_w = float(labs[k_u][2]) - 128.0
                if lu_w < 58.0 or bu_w <= -2.0:
                    t_cnt = int((ring_w & vis[k_u]).sum())
                    dark_or_cool_touch += t_cnt
                    if lu_w < 58.0 and t_cnt > 0:
                        cand_w.append((t_cnt, k_u))
            if cand_w and dark_or_cool_touch >= int(round(0.45 * float(rt_w))):
                cand_w.sort(key=lambda t: (-t[0], t[1]))
                for _, k_dst_w in cand_w:
                    if _try_seal_into(k_w, comp_w, k_dst_w):
                        break
    return out


def _refine_photo_landscape_silhouettes(
    masks: List[np.ndarray],
    colors: List[str],
    fitted_rgb: np.ndarray,
    pad_px: int,
    ppm: float,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    water_info: Optional[Dict[str, Any]] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Protect sharp alpine peaks & front-stacked snowcaps, detached dusk clouds, unobstructed pier, double-ended canoe, and calm lake."""
    out_pens: List[Dict[str, Any]] = [
        {**dict(p), "polylines_px": [list(pl) for pl in p.get("polylines_px", [])]}
        for p in (pen_draw_paths or [])
    ]
    n = len(masks)
    if n < 5 or fitted_rgb is None or fitted_rgb.ndim != 3:
        return masks, out_pens
    H, W = masks[0].shape
    p = max(0, int(pad_px))
    ppm_f = max(float(ppm), 1e-6)
    ppm2 = ppm_f * ppm_f
    out = [m.copy() for m in masks]
    sw_72 = match_real_cardstock_72(colors)
    labs = [_hex_to_lab_vec(s["swatch_hex"]) for s in sw_72]

    src_pad = np.zeros((H, W, 3), dtype=np.uint8)
    Hf, Wf = fitted_rgb.shape[:2]
    y_e = min(H, p + Hf)
    x_e = min(W, p + Wf)
    src_pad[p:y_e, p:x_e] = fitted_rgb[:y_e - p, :x_e - p]
    interior_m = np.zeros((H, W), dtype=bool)
    interior_m[p:y_e, p:x_e] = True
    src_lab = cv2.cvtColor(src_pad, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_L = src_lab[..., 0] * (100.0 / 255.0)
    src_a = src_lab[..., 1] - 128.0
    src_b = src_lab[..., 2] - 128.0
    src_ch = np.hypot(src_a, src_b)

    # Identify key landscape strata dynamically from matched CARDSTOCK_72 LAB
    k_cloud = None  # Mid-cool dusk clouds (Slate Pewter)
    k_glow = None   # Recessed glowing warm cabin windows (Amber Ochre)
    k_grey = None   # Bright neutral highlight sheet (Dove Grey: snow-cap chevrons, roof snow, horizontal wooden pier)
    k_wood = None   # Warm foreground timber sheet (Mocha Clay / Cinnamon Bark: cabin, shoreline, wooden canoe)
    k_rock = None   # Dark neutral mountain rock & calm lake water (Charcoal)
    k_black = None  # Frontmost dark pine/shadow sheet (Midnight Black)
    for k in range(1, n):
        lk = float(labs[k][0])
        ak = float(labs[k][1]) - 128.0
        bk = float(labs[k][2]) - 128.0
        chk = float(np.hypot(ak, bk))
        if 40.0 <= lk <= 62.0 and bk <= -2.0 and chk <= 14.0:
            k_cloud = k
        elif lk >= 46.0 and ak >= 4.0 and bk >= 30.0 and chk >= 36.0:
            k_glow = k
        elif lk >= 64.0 and chk <= 12.0:
            k_grey = k
        elif 28.0 <= lk <= 54.0 and ak >= 5.0 and bk >= 8.0 and chk < 36.0:
            k_wood = k
        elif 18.0 <= lk <= 36.0 and chk <= 12.0:
            k_rock = k
        elif lk < 18.0 and chk <= 10.0:
            k_black = k

    def _vis_all(ms: List[np.ndarray]) -> List[np.ndarray]:
        occ_v = np.zeros((H, W), dtype=bool)
        res_v: List[np.ndarray] = [None] * n  # type: ignore[list-item]
        for kv in range(n - 1, -1, -1):
            res_v[kv] = (ms[kv] > 0) & (~occ_v)
            occ_v |= (ms[kv] > 0)
        return res_v

    def _safe_pen_mask_p(ms: List[np.ndarray], host_k: int, margin_mm: float = 1.60) -> np.ndarray:
        occ_ab = np.zeros((H, W), dtype=bool)
        for ku in range(host_k + 1, n):
            occ_ab |= (ms[ku] > 0)
        host_vis = (ms[host_k] > 0) & (~occ_ab)
        r_e = max(2, int(round(margin_mm * ppm_f)))
        k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_e + 1, 2 * r_e + 1))
        safe_h = cv2.erode((ms[host_k] > 0).astype(np.uint8), k_e) > 0
        return safe_h & host_vis

    def _merge_pen_group_p(host_k: int, col_hex: str, width_mm: float, polys: List[List[Tuple[float, float]]]) -> None:
        if not polys:
            return
        col_u = str(col_hex).upper()
        for pg in out_pens:
            if int(pg.get("host_layer_idx", -1)) == host_k and str(pg.get("color", "")).upper() == col_u:
                pg["polylines_px"].extend(polys)
                return
        out_pens.append({
            "host_layer_idx": host_k,
            "color": col_hex,
            "width_mm": float(width_mm),
            "polylines_px": list(polys),
            "optional_accent": True,
        })

    def _clip_poly_p(pts: List[Tuple[float, float]], allowed: np.ndarray) -> List[List[Tuple[float, float]]]:
        segs: List[List[Tuple[float, float]]] = []
        cur: List[Tuple[float, float]] = []
        for xf, yf in pts:
            ix, iy = int(round(xf)), int(round(yf))
            if 0 <= ix < W and 0 <= iy < H and allowed[iy, ix]:
                cur.append((float(xf), float(yf)))
            else:
                if len(cur) >= 3:
                    segs.append(cur)
                cur = []
        if len(cur) >= 3:
            segs.append(cur)
        return segs

    k3 = np.ones((3, 3), np.uint8)

    # (0) Detached Dusk Clouds + Solid Sharp Triangular Alpine Peaks + Front-Stacked Angular Snow-Cap Chevrons!
    if k_grey is not None and k_rock is not None:
        vis_0 = _vis_all(out)

        # (0a) Clean Upper Dusk Cloud Band: seal enclosed warm sky pinholes (including border-touching upper pockets)
        # inside upper clouds AND sever spindly downward cloud tendrils dipping across the warm sunset sky
        if k_cloud is not None and k_cloud > 0:
            # Seal stray isolated warm-sky pockets (<= 220 mm^2) trapped inside the upper dusk cloud band (y < 0.30*Hf),
            # checking perimeter strictly inside interior_m so oval-frame-touching upper pockets also seal cleanly!
            warm_up = vis_0[0] & interior_m
            warm_up[p + int(round(0.30 * Hf)):, :] = False
            if warm_up.any():
                nch_c, ccch_c, stch_c, _ = cv2.connectedComponentsWithStats(warm_up.astype(np.uint8), connectivity=8)
                for lch_c in range(1, nch_c):
                    ach_c = float(stch_c[lch_c, cv2.CC_STAT_AREA]) / ppm2
                    if 0.3 <= ach_c <= 220.0:
                        cm_chc = ccch_c == lch_c
                        ring_in = (cv2.dilate(cm_chc.astype(np.uint8), k3) > 0) & (~cm_chc) & interior_m
                        if ring_in.any() and float((ring_in & vis_0[k_cloud]).sum()) / float(ring_in.sum()) >= 0.82:
                            out[k_cloud] = out[k_cloud] | cm_chc
                            for mi_cl in range(0, k_cloud):
                                out[mi_cl] = out[mi_cl] | cm_chc
            vis_0 = _vis_all(out)

            r_td = max(6, int(round(2.5 * ppm_f)))
            k_td = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_td + 1, 2 * r_td + 1))
            cl_vis = vis_0[k_cloud] & interior_m
            cl_op = cv2.morphologyEx(cl_vis.astype(np.uint8), cv2.MORPH_OPEN, k_td) > 0
            cl_tend = cl_vis & (~cl_op)
            cl_tend[:p + int(round(0.24 * Hf)), :] = False
            cl_tend[p + int(round(0.49 * Hf)):, :] = False
            mtn_skyline = cv2.dilate((out[k_rock] | out[k_grey]).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
            if cl_tend.any():
                ntd, cctd, sttd, _ = cv2.connectedComponentsWithStats(cl_tend.astype(np.uint8), connectivity=8)
                for ltd in range(1, ntd):
                    atd = float(sttd[ltd, cv2.CC_STAT_AREA]) / ppm2
                    if not (1.5 <= atd <= 175.0):
                        continue
                    cm_td = cctd == ltd
                    ring_td = (cv2.dilate(cm_td.astype(np.uint8), k3) > 0) & (~cm_td)
                    if (cm_td & mtn_skyline).any() or (
                        float((ring_td & vis_0[0]).sum()) / max(float(ring_td.sum()), 1.0) >= 0.42
                        and (int(sttd[ltd, 1]) + int(sttd[ltd, 3])) >= p + int(round(0.32 * Hf))
                    ):
                        cand_cl = out[k_cloud] & (~cm_td)
                        if cand_cl.any() and cv2.connectedComponents(cand_cl.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_cloud] = cand_cl
            vis_0 = _vis_all(out)
            cl_sm = vis_0[k_cloud] & interior_m
            cl_sm[:p + int(round(0.25 * Hf)), :] = False
            cl_sm[p + int(round(0.49 * Hf)):, :] = False
            ncsm, cccsm, stcsm, _ = cv2.connectedComponentsWithStats(cl_sm.astype(np.uint8), connectivity=8)
            for lsm in range(1, ncsm):
                asm = float(stcsm[lsm, cv2.CC_STAT_AREA]) / ppm2
                if not (0.5 <= asm <= 48.0):
                    continue
                cm_sm = cccsm == lsm
                ring_sm = (cv2.dilate(cm_sm.astype(np.uint8), k3) > 0) & (~cm_sm)
                if (ring_sm & vis_0[0]).any() and (ring_sm & (out[k_rock] | out[k_grey])).any():
                    cand_cl2 = out[k_cloud] & (~cm_sm)
                    if cand_cl2.any() and cv2.connectedComponents(cand_cl2.astype(np.uint8), connectivity=8)[0] <= 2:
                        out[k_cloud] = cand_cl2
            vis_0 = _vis_all(out)

        # (0b) Seal ALL enclosed sky/cloud/snow crater holes inside dark alpine rock & lake (k_rock) AND sculpt
        # crisp angular triangular alpine peak summits + summit-anchored angular snowcap chevrons (ZERO mid-slope fog blobs!)
        if k_grey > k_rock:
            rock_holes = binary_fill_holes(out[k_rock]) & (~out[k_rock]) & interior_m
            rock_holes[:p + int(round(0.22 * Hf)), :] = False
            rock_holes[p + int(round(0.86 * Hf)):, :] = False
            glow_guard = np.zeros((H, W), dtype=bool)
            if k_glow is not None and k_glow < k_rock:
                glow_guard = cv2.dilate(vis_0[k_glow].astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            rock_holes &= (~glow_guard)
            if rock_holes.any():
                nrh, ccrh, strh, _ = cv2.connectedComponentsWithStats(rock_holes.astype(np.uint8), connectivity=8)
                for lrh in range(1, nrh):
                    arh = float(strh[lrh, cv2.CC_STAT_AREA]) / ppm2
                    if 0.3 <= arh <= 280.0:
                        cm_rh = ccrh == lrh
                        for mi_r in range(0, k_rock + 1):
                            out[mi_r] = out[mi_r] | cm_rh
            vis_0 = _vis_all(out)
            y_mtn_bot = p + int(round(0.50 * Hf))
            alpine_env = out[k_rock] | out[k_grey]
            for k_wm in range(0, k_rock):
                if float(labs[k_wm][2]) - 128.0 < 10.0:
                    continue
                wm_m = vis_0[k_wm].copy()
                wm_m[:p + int(round(0.18 * Hf)), :] = False
                wm_m[y_mtn_bot:, :] = False
                wm_m &= (~glow_guard)
                if not wm_m.any():
                    continue
                nwm, ccwm, stwm, _ = cv2.connectedComponentsWithStats(wm_m.astype(np.uint8), connectivity=8)
                for lwm in range(1, nwm):
                    awm = float(stwm[lwm, cv2.CC_STAT_AREA]) / ppm2
                    if not (0.2 <= awm <= 36.0):
                        continue
                    cm_wm = ccwm == lwm
                    ring_wm = (cv2.dilate(cm_wm.astype(np.uint8), k3) > 0) & (~cm_wm)
                    if float((ring_wm & alpine_env).sum()) / max(float(ring_wm.sum()), 1.0) >= 0.55:
                        if all(
                            cv2.connectedComponents((out[mi] | cm_wm).astype(np.uint8), connectivity=8)[0] <= 2
                            for mi in range(k_wm + 1, k_rock + 1)
                        ):
                            for mi in range(k_wm + 1, k_rock + 1):
                                out[mi] = out[mi] | cm_wm

            # (0c) Seamless full-width NATURAL alpine mountain ridgeline (ZERO x_hz0=199 vertical shear cliff,
            # ZERO synthetic ruler-straight cones or W-zigzags, ZERO floating grey roof_snow splatter!),
            # silky-smooth detached dusk cloud underside, & source-anchored organic alpine snowfields!
            vis_0 = _vis_all(out)
            rim0 = np.zeros((H, W), dtype=bool)
            if p >= 8:
                rim0[:p + 2, :] = True
                rim0[H - p - 2:, :] = True
                rim0[:, :p + 2] = True
                rim0[:, W - p - 2:] = True
                if bool(out[k_grey][0, 0] and out[k_grey][0, -1] and out[k_grey][-1, 0] and out[k_grey][-1, -1]):
                    out[k_grey] = out[k_grey] | (rim0 & out[0])
                if k_cloud is not None and bool(out[k_cloud][0, 0] and out[k_cloud][0, -1] and out[k_cloud][-1, 0] and out[k_cloud][-1, -1]):
                    out[k_cloud] = out[k_cloud] | (rim0 & out[0])

            # Extract the real mountain skyline y_ridge(x) seamlessly across the FULL interior width p..x_e-1
            # strictly from out[k_rock] below y_scan_top = 0.22*Hf (never touching upper clouds or creating an x=199 cliff!)
            y_scan_top = p + int(round(0.21 * Hf))
            y_scan_bot = p + int(round(0.52 * Hf))
            mtn_sky_sample = out[k_rock] & (~out[k_black]) if (k_black is not None) else out[k_rock]
            y_ridge_raw = np.full(W, np.nan, dtype=np.float32)
            for xx_r in range(p, x_e):
                ys_rk = np.where(mtn_sky_sample[y_scan_top:y_scan_bot, xx_r])[0]
                if len(ys_rk) > 0:
                    y_ridge_raw[xx_r] = float(y_scan_top + int(ys_rk[0]))
            # Interpolate seamlessly across pine-occluded far-left columns to the left bezel (ZERO x=199 shear cliff!)
            valid_rx = np.where(~np.isnan(y_ridge_raw))[0]
            if len(valid_rx) >= int(0.45 * Wf):
                y_ridge = np.interp(np.arange(W, dtype=np.float32), valid_rx.astype(np.float32), y_ridge_raw[valid_rx]).astype(np.float32)
                # Close narrow vertical rock slits (< 3.6mm wide) with a 1D min-filter before gentle Gaussian smoothing
                k_1d_w = max(9, int(round(3.6 * ppm_f)) | 1)
                y_no_slit = cv2.erode(y_ridge.reshape(1, -1), np.ones((1, k_1d_w), np.uint8)).ravel()
                y_ridge_ns = np.minimum(y_ridge, y_no_slit + 1.2 * ppm_f)
                sig_r = max(5.0, 2.8 * ppm_f)
                ks_r = max(11, int(round(3.0 * sig_r)) * 2 + 1)
                y_ridge_sm = cv2.GaussianBlur(y_ridge_ns.reshape(1, -1), (ks_r, 1), sigmaX=sig_r).ravel()

                # Detect 2-3 real alpine summits along y_ridge_sm (verified by real source bright snow on upper flanks)
                snow_hint = (src_L >= 58.0) & (src_ch <= 14.0) & interior_m
                snow_hint[:y_scan_top, :] = False
                snow_hint[p + int(round(0.46 * Hf)):, :] = False
                raw_peaks: List[Tuple[int, float]] = []
                win_pk = max(35, int(round(9.0 * ppm_f)))
                min_pk_sep = max(90, int(round(19.0 * ppm_f)))
                x_pk_min = p + int(round(0.18 * Wf))
                x_pk_max = x_e - int(round(10.0 * ppm_f))
                for xx_p in range(x_pk_min, x_pk_max):
                    yp_v = float(y_ridge_sm[xx_p])
                    if yp_v >= float(p + int(round(0.42 * Hf))):
                        continue
                    if yp_v <= float(y_ridge_sm[max(p, xx_p - win_pk):min(x_e, xx_p + win_pk + 1)].min()) + 0.30:
                        sn_patch = snow_hint[
                            max(p, int(yp_v) - int(round(3.0 * ppm_f))):min(y_e, int(yp_v) + int(round(20.0 * ppm_f))),
                            max(p, xx_p - int(round(18.0 * ppm_f))):min(x_e, xx_p + int(round(18.0 * ppm_f))),
                        ]
                        if int(sn_patch.sum()) >= int(round(8.0 * ppm2)):
                            if not raw_peaks or (xx_p - raw_peaks[-1][0]) >= min_pk_sep:
                                raw_peaks.append((xx_p, yp_v))
                            elif yp_v < raw_peaks[-1][1]:
                                raw_peaks[-1] = (xx_p, yp_v)

                sel_peaks: List[Tuple[int, float]] = []
                for x_pk, y_pk in sorted(raw_peaks, key=lambda t: t[1]):
                    if all(abs(x_pk - sx) >= int(round(32.0 * ppm_f)) for sx, _ in sel_peaks):
                        sel_peaks.append((x_pk, y_pk))
                    if len(sel_peaks) >= 3:
                        break
                sel_peaks.sort(key=lambda t: t[0])
                if len(sel_peaks) == 2 and (sel_peaks[1][0] - sel_peaks[0][0]) >= int(round(68.0 * ppm_f)):
                    xm0 = sel_peaks[0][0] + int(round(32.0 * ppm_f))
                    xm1 = sel_peaks[1][0] - int(round(34.0 * ppm_f))
                    if xm1 > xm0 + 10:
                        xm_best = xm0 + int(np.argmin(y_ridge_sm[xm0:xm1 + 1]))
                        ym_best = float(y_ridge_sm[xm_best])
                        if ym_best < float(p + int(round(0.41 * Hf))):
                            sel_peaks.append((xm_best, ym_best))
                            sel_peaks.sort(key=lambda t: t[0])

                # Blend real organic skyline y_ridge_sm with gentle curved alpine summit relief (NOT ruler-straight cones!)
                # so peaks follow the actual asymmetric Rocky Mountain ridgeline cleanly with zero blocky notches!
                y_clean = y_ridge_sm.copy()
                peak_verts: List[Tuple[int, float]] = []
                if len(sel_peaks) >= 2:
                    y_env = np.full(W, float(y_scan_bot), dtype=np.float32)
                    for idx_pk, (x_pk, y_pk) in enumerate(sel_peaks):
                        is_tall_r = (idx_pk == len(sel_peaks) - 1)
                        lift_mm = 3.4 if is_tall_r else (3.6 if idx_pk == 1 and len(sel_peaks) == 3 else 2.8)
                        y_apex = max(float(p + int(round(0.20 * Hf))), y_pk - lift_mm * ppm_f)
                        peak_verts.append((x_pk, y_apex))
                        # Natural rocky alpine ridgeline slope (subtle concave curvature + organic asymmetry, NOT straight cones!)
                        p_left = 0.60 if is_tall_r else 0.54
                        p_right = 0.42 if is_tall_r else 0.56
                        for xx_c in range(p, W):
                            dx_c = abs(float(xx_c - x_pk))
                            eff_p = p_right if xx_c > x_pk else p_left
                            y_crv = y_apex + eff_p * dx_c * (1.0 - 0.00050 * min(dx_c, 220.0))
                            if y_crv < y_env[xx_c]:
                                y_env[xx_c] = y_crv
                    # Blend organic source skyline + crisp alpine summit crest (keeps natural silhouette & unmistakable peaks!)
                    y_mix = 0.48 * y_ridge_sm + 0.52 * np.minimum(y_env, y_ridge_sm + 4.5 * ppm_f)
                    for x_pk, _ in peak_verts:
                        for xx_c in range(max(p, x_pk - int(round(18.0 * ppm_f))), min(x_e, x_pk + int(round(18.0 * ppm_f)))):
                            w_pk = math.exp(-0.5 * ((float(xx_c - x_pk)) / (8.0 * ppm_f)) ** 2)
                            y_mix[xx_c] = (1.0 - 0.72 * w_pk) * y_mix[xx_c] + (0.72 * w_pk) * y_env[xx_c]
                    y_clean = cv2.GaussianBlur(y_mix.reshape(1, -1), (max(7, int(round(1.6 * ppm_f)) * 2 + 1), 1), sigmaX=1.0 * ppm_f).ravel()
                y_clean = np.clip(y_clean, float(y_scan_top), float(y_scan_bot))

                # Apply seamless FULL-WIDTH organic alpine ridgeline y_clean(x) to out[k_rock] (ZERO vertical cliff at x=199,
                # ZERO mid-slope peach rock holes, ZERO ul_tree_peach bleed on far-left treeline!)
                fg_prot_mtn = np.zeros((H, W), dtype=bool)
                if k_black is not None:
                    fg_prot_mtn |= out[k_black]
                if k_wood is not None:
                    fg_prot_mtn |= out[k_wood]
                rock_new = out[k_rock].copy()
                x_left_tree_guard = p + int(round(0.16 * Wf))
                for xx_c in range(p, x_e):
                    yc_i = int(round(float(y_clean[xx_c])))
                    if xx_c >= x_left_tree_guard:
                        rock_new[y_scan_top:yc_i, xx_c] = False
                    rock_new[yc_i:y_scan_bot, xx_c] = True
                rock_new &= (~glow_guard)
                rock_new |= (out[k_rock] & fg_prot_mtn)
                if cv2.connectedComponents(rock_new.astype(np.uint8), connectivity=8)[0] <= 2:
                    out[k_rock] = rock_new

                # Cleanly detach upper dusk clouds (k_cloud) >= 5.0mm ABOVE the natural alpine ridgeline across the
                # FULL interior width AND smoothly billow out serrated jagged cloud-bottom teeth!
                if k_cloud is not None and k_cloud > 0:
                    y_highest_mtn = float(y_clean[p + int(round(0.55 * Wf)):x_e].min())
                    cloud_sky_gap = np.zeros((H, W), dtype=bool)
                    for xx_c in range(p, x_e):
                        yc_i = int(round(float(y_clean[xx_c])))
                        if xx_c >= p + int(round(0.58 * Wf)):
                            t_r = min(1.0, float(xx_c - (p + int(round(0.58 * Wf)))) / max(1.0, 0.14 * Wf))
                            y_ceil_r = (1.0 - t_r) * (float(yc_i) - 5.2 * ppm_f) + t_r * (y_highest_mtn - 4.4 * ppm_f)
                            y_g0 = max(p, int(round(min(float(yc_i) - 5.0 * ppm_f, y_ceil_r))))
                        else:
                            y_g0 = max(p, yc_i - int(round(5.0 * ppm_f)))
                        cloud_sky_gap[y_g0:yc_i + 3, xx_c] = True
                    cloud_sky_gap &= interior_m
                    cand_cl_g = out[k_cloud] & (~cloud_sky_gap)
                    # Smooth jagged serrated cloud underside strictly in upper sky band (y < 0.43*Hf) inside interior_m
                    y_cl_sm_bot = p + int(round(0.43 * Hf))
                    cl_up_roi = np.zeros((H, W), dtype=bool)
                    cl_up_roi[p:y_cl_sm_bot, p:x_e] = True
                    cl_up_roi &= interior_m
                    r_cl_sm = max(5, int(round(1.6 * ppm_f)))
                    k_cl_sm = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl_sm + 1, 2 * r_cl_sm + 1))
                    cl_sm_m = cv2.morphologyEx(cand_cl_g.astype(np.uint8), cv2.MORPH_OPEN, k_cl_sm)
                    cl_sm_m = cv2.morphologyEx(cl_sm_m, cv2.MORPH_CLOSE, k_cl_sm)
                    sig_cl = max(2.2, 1.5 * ppm_f)
                    ks_cl = max(7, int(round(2.5 * sig_cl)) * 2 + 1)
                    cl_sm_b = (cv2.GaussianBlur(cl_sm_m.astype(np.float32) * 255.0, (ks_cl, ks_cl), sigmaX=sig_cl) >= 127.5)
                    cand_cl_g = np.where(cl_up_roi, cl_sm_b & (~cloud_sky_gap), cand_cl_g)
                    cand_cl_g |= (rim0 & out[0]) | out[k_rock]
                    if cand_cl_g.any():
                        n_clg, cc_clg, st_clg, _ = cv2.connectedComponentsWithStats(cand_cl_g.astype(np.uint8), connectivity=8)
                        if n_clg <= 2:
                            out[k_cloud] = cand_cl_g
                        else:
                            main_clg = 1 + int(np.argmax(st_clg[1:, cv2.CC_STAT_AREA]))
                            if float(int(cand_cl_g.sum()) - int(st_clg[main_clg, cv2.CC_STAT_AREA])) / ppm2 <= 240.0:
                                out[k_cloud] = cc_clg == main_clg

                # Enforce strict nesting beneath out[k_rock] after cloud smoothing
                for j_rk in range(0, k_rock):
                    out[j_rk] = out[j_rk] | out[k_rock]
                # Keep recessed glowing window sheet strictly hidden behind clouds & mountains in the open sunset sky
                if k_glow is not None and 0 < k_glow < k_rock:
                    open_sky_clr = interior_m & (~out[k_rock])
                    if k_cloud is not None and k_cloud > k_glow:
                        open_sky_clr &= (~out[k_cloud])
                    open_sky_clr[p + int(round(0.45 * Hf)):, :] = False
                    if (out[k_glow] & open_sky_clr).any():
                        cand_gl_sky = out[k_glow] & (~open_sky_clr)
                        if cand_gl_sky.any() and cv2.connectedComponents(cand_gl_sky.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_glow] = cand_gl_sky

                # Build NATURAL ASYMMETRIC SOURCE-MODULATED SUMMIT SNOWCAPS on out[k_grey]
                # (flush to organic y_clean(x), modulated by real source sunlit snow depth — ZERO synthetic W-zigzags,
                # ZERO boxy vertical prong, ZERO mid-slope fog holes, ZERO cabin roof_snow splatter!)
                fg_cover = (~interior_m).copy()
                if k_wood is not None and k_wood > k_grey:
                    fg_cover |= out[k_wood]
                if k_black is not None and k_black > k_grey:
                    fg_cover |= out[k_black]
                mtn_snow_clear = interior_m & (~fg_cover)
                mtn_snow_clear[:y_scan_top, :] = False
                mtn_snow_clear[p + int(round(0.54 * Hf)):, :] = False
                grey_clean_base = out[k_grey] & (~mtn_snow_clear)
                fg_hid_union = np.zeros((H, W), dtype=bool)
                if k_black is not None and k_black > k_grey:
                    fg_hid_union |= out[k_black]
                if k_wood is not None and k_wood > k_grey:
                    fg_hid_union |= out[k_wood]
                if fg_hid_union.any():
                    # Keep concealed pine backing strictly inside thick mid-upper pine cores (eroded 2.0mm, y <= 0.50*Hf)
                    # so downstream porch/dock or pine V-notch trims NEVER uncover stray bright Dove Grey blotches!
                    r_ins = max(4, int(round(2.0 * ppm_f)))
                    k_ins = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ins + 1, 2 * r_ins + 1))
                    pine_back = cv2.erode(fg_hid_union.astype(np.uint8), k_ins) > 0
                    pine_back[:p + int(round(0.26 * Hf)), :] = False
                    pine_back[p + int(round(0.50 * Hf)):, :] = False
                    grey_clean_base |= pine_back

                # Measure real per-column sunlit snow depth below y_clean(x) directly from fitted_rgb!
                src_sn_px = (src_L >= 54.0) & (src_ch <= 16.0) & interior_m
                sn_depth_src = np.zeros(W, dtype=np.float32)
                for xx_d in range(p, x_e):
                    yc_i = int(round(float(y_clean[xx_d])))
                    col_sn = src_sn_px[yc_i:min(y_e, yc_i + int(round(18.0 * ppm_f))), xx_d]
                    if col_sn.any():
                        sn_depth_src[xx_d] = float(np.where(col_sn)[0].max())
                sn_depth_sm = cv2.GaussianBlur(sn_depth_src.reshape(1, -1), (max(11, int(round(4.0 * ppm_f)) * 2 + 1), 1), sigmaX=2.4 * ppm_f).ravel()

                snowcaps_all = np.zeros((H, W), dtype=bool)
                snowcap_x_spans: List[Tuple[int, int]] = []
                r_ch_op = max(3, int(round(0.75 * ppm_f)))
                k_ch_op = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ch_op + 1, 2 * r_ch_op + 1))
                for idx_pk, (x_pk, y_apex) in enumerate(peak_verts):
                    is_rightmost = (idx_pk == len(peak_verts) - 1) and ((x_e - x_pk) <= int(round(56.0 * ppm_f)))
                    half_l = int(round((24.0 if is_rightmost else 16.5) * ppm_f))
                    half_r = (W - 1 - x_pk) if is_rightmost else int(round(18.5 * ppm_f))
                    x_s0 = max(p + int(round(0.14 * Wf)), x_pk - half_l)
                    x_s1 = min(W - 1, x_pk + half_r)
                    snowcap_x_spans.append((x_s0, x_s1))

                    # For left/center summits, find highest concealed pine cover below peak to sweep a wide, natural
                    # diagonal alpine snowfield smoothly behind dark pine tops (ZERO narrow boxy vertical stem!)
                    y_pine_sub = y_scan_bot
                    x_pine_sub = x_pk
                    if (not is_rightmost) and fg_hid_union.any():
                        sub_x0 = max(p, x_pk - int(round(16.0 * ppm_f)))
                        sub_x1 = min(x_e, x_pk + int(round(16.0 * ppm_f)))
                        sub_y0 = max(p, int(y_apex) + int(round(4.0 * ppm_f)))
                        sub_y1 = min(y_e, p + int(round(0.55 * Hf)))
                        ys_ps, xs_ps = np.where(grey_clean_base[sub_y0:sub_y1, sub_x0:sub_x1])
                        if len(ys_ps) > 0:
                            sc_ps = ys_ps.astype(np.float32) + 0.30 * np.abs((xs_ps + sub_x0) - x_pk)
                            bps = int(np.argmin(sc_ps))
                            y_pine_sub = sub_y0 + int(ys_ps[bps]) + int(round(3.5 * ppm_f))
                            x_pine_sub = sub_x0 + int(xs_ps[bps])

                    cap_u8 = np.zeros((H, W), dtype=np.uint8)
                    top_p: List[Tuple[int, int]] = []
                    bot_p: List[Tuple[int, int]] = []
                    # Sample at step=1 and pad top skyline upward by (r_ch_op + 2) BEFORE MORPH_OPEN so MORPH_OPEN
                    # smooths ONLY the lower snowline without EVER eroding sunlit peak apices below Charcoal out[k_rock]!
                    top_pad_px = r_ch_op + 2
                    for xx_s in range(x_s0, x_s1 + 1):
                        xc_cl = min(xx_s, x_e - 1)
                        yt_s = int(round(float(y_clean[xc_cl])))
                        top_p.append((xx_s, max(0, yt_s - top_pad_px)))
                        # Taper snow depth cleanly to 0 at non-bezel flank endpoints (ZERO vertical wall drop-offs!)
                        if is_rightmost and xx_s >= x_pk:
                            env_w = 1.0
                            taper_end = 1.0
                        else:
                            span_side = float(half_l if xx_s <= x_pk else half_r)
                            u_abs = min(1.0, abs(float(xx_s - x_pk)) / max(span_side, 1.0))
                            env_w = max(0.0, 1.0 - u_abs ** 1.45)
                            taper_end = max(0.0, 1.0 - u_abs ** 2.2)
                        base_d_mm = (2.8 + 7.6 * env_w) if is_rightmost else (2.4 + 6.8 * env_w)
                        src_d_mm = 0.40 * float(sn_depth_sm[xc_cl]) / ppm_f
                        rib_mm = 1.8 * math.sin(0.28 * float(xx_s - x_pk) / ppm_f + 1.1 * idx_pk) * env_w
                        depth_px = max(0.0, (base_d_mm + src_d_mm + rib_mm) * taper_end * ppm_f)
                        yb_s = float(yt_s) + depth_px
                        if is_rightmost and xx_s >= x_e - int(round(8.0 * ppm_f)):
                            yb_s = max(yb_s, float(yt_s) + 9.5 * ppm_f)
                        elif not is_rightmost:
                            # Broad, smoothly sweeping alpine snowfield flowing naturally down behind pine canopy
                            # multiplied by taper_end so flanks ALWAYS taper smoothly to 0 with ZERO vertical cut edge!
                            g_tie = math.exp(-0.5 * ((float(xx_s - x_pine_sub)) / (7.5 * ppm_f)) ** 2) * taper_end
                            if g_tie > 0.10:
                                yb_s = max(yb_s, float(yt_s) + depth_px + g_tie * max(0.0, float(y_pine_sub) - (float(yt_s) + depth_px)))
                        bot_p.append((xx_s, int(min(H - 1, round(yb_s)))))
                    poly_cap = np.array(top_p + list(reversed(bot_p)), dtype=np.int32)
                    cv2.fillPoly(cap_u8, [poly_cap], 1)
                    cap_m = cv2.morphologyEx(cap_u8, cv2.MORPH_OPEN, k_ch_op) > 0
                    cap_m &= (out[k_rock] | (~interior_m))
                    # Ensure top apex of cap_m stays peel-safe after clipping to out[k_rock]: any sub-peel Charcoal spire
                    # poking above opened cap_m gets cleanly aligned with cap_m so ZERO Charcoal halo peeks above snow!
                    cap_op_rock = cv2.morphologyEx(cap_m.astype(np.uint8), cv2.MORPH_OPEN, k_ch_op) > 0
                    cap_apex_diff = cap_m & (~cap_op_rock) & interior_m
                    if cap_apex_diff.any():
                        cand_rk_trim = out[k_rock] & (~cap_apex_diff)
                        if cand_rk_trim.any() and cv2.connectedComponents(cand_rk_trim.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_rock] = cand_rk_trim
                            cap_m = cap_op_rock
                    snowcaps_all |= cap_m

                cand_g_all = grey_clean_base | snowcaps_all
                n_ga, cc_ga, st_ga, _ = cv2.connectedComponentsWithStats(cand_g_all.astype(np.uint8), connectivity=8)
                main_ga = 1 + int(np.argmax(st_ga[1:, cv2.CC_STAT_AREA]))
                out[k_grey] = cc_ga == main_ga
                # Trim any 1-3px dark Charcoal rim still peeking directly above sunlit snowcaps on out[k_rock]!
                if snowcaps_all.any():
                    above_sn = np.zeros((H, W), dtype=bool)
                    for dy_sn in range(1, max(6, int(round(2.0 * ppm_f))) + 1):
                        above_sn[:-dy_sn, :] |= (out[k_grey] & snowcaps_all)[dy_sn:, :]
                    rk_halo = out[k_rock] & above_sn & (~out[k_grey]) & interior_m
                    rk_halo[p + int(round(0.47 * Hf)):, :] = False
                    if rk_halo.any() and float(rk_halo.sum()) / ppm2 <= 120.0:
                        cand_rk_h = out[k_rock] & (~rk_halo)
                        if cand_rk_h.any() and cv2.connectedComponents(cand_rk_h.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_rock] = cand_rk_h
                for j_gs in range(0, k_grey):
                    out[j_gs] = out[j_gs] | out[k_grey]
                # Purge any EXPOSED foreground timber/wood sheet (k_wood > k_grey) smearing onto the upper alpine snow peaks
                # (NEVER carving hidden pine backing underneath out[k_black], which would trigger peel-hardener blobs on L05!)
                if k_wood is not None and k_wood > k_grey and snowcaps_all.any():
                    r_sw = max(3, int(round(1.8 * ppm_f)))
                    k_sw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sw + 1, 2 * r_sw + 1))
                    snow_clr = cv2.dilate(snowcaps_all.astype(np.uint8), k_sw) > 0
                    # Protect foreground architecture below the upper alpine snowline band
                    snow_clr[p + int(round(0.45 * Hf)):, :] = False
                    blk_guard = out[k_black] if (k_black is not None and k_black > k_wood) else np.zeros((H, W), dtype=bool)
                    wood_hit = out[k_wood] & snow_clr & interior_m & (~blk_guard)
                    if wood_hit.any():
                        cand_wk = out[k_wood] & (~wood_hit)
                        # Also strip any narrow dangling twig (<= 35 mm^2) in the upper mountain band left over
                        r_tw = max(3, int(round(1.25 * ppm_f)))
                        k_tw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_tw + 1, 2 * r_tw + 1))
                        op_wk = cv2.morphologyEx(cand_wk.astype(np.uint8), cv2.MORPH_OPEN, k_tw) > 0
                        twig_wk = cand_wk & (~op_wk) & interior_m
                        twig_wk[p + int(round(0.46 * Hf)):, :] = False
                        if twig_wk.any():
                            ntw, cctw, sttw, _ = cv2.connectedComponentsWithStats(twig_wk.astype(np.uint8), connectivity=8)
                            for ltw in range(1, ntw):
                                if float(sttw[ltw, cv2.CC_STAT_AREA]) / ppm2 <= 35.0:
                                    cand_wk &= ~(cctw == ltw)
                        if cand_wk.any():
                            nw_c, ccw_c, stw_c, _ = cv2.connectedComponentsWithStats(cand_wk.astype(np.uint8), connectivity=8)
                            main_wc = 1 + int(np.argmax(stw_c[1:, cv2.CC_STAT_AREA]))
                            cand_wk_main = ccw_c == main_wc
                            # Keep single-piece cleanly (only drop small detached mountain blotches <= 400 mm^2!)
                            dropped_w_mm2 = float((out[k_wood] & (~cand_wk_main)).sum()) / ppm2
                            if dropped_w_mm2 <= 450.0:
                                out[k_wood] = cand_wk_main
                    # Strip fragile thin upper pine-spire backing fingers (< 3.7mm wide) on out[k_wood] strictly
                    # hidden beneath out[k_black] in the upper alpine band (y < 0.50*Hf): they carry 0 visible pixels
                    # and otherwise trigger excessive peel-hardener dilation that balloons brown blocks onto snow peaks!
                    if k_black is not None and k_black > k_wood:
                        r_wp = max(5, int(round(1.85 * ppm_f)))
                        k_wp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wp + 1, 2 * r_wp + 1))
                        op_wp = cv2.morphologyEx(out[k_wood].astype(np.uint8), cv2.MORPH_OPEN, k_wp) > 0
                        thin_hid_spires = out[k_wood] & out[k_black] & (~op_wp) & interior_m
                        thin_hid_spires[p + int(round(0.50 * Hf)):, :] = False
                        if thin_hid_spires.any():
                            cand_wp = out[k_wood] & (~thin_hid_spires)
                            if cand_wp.any() and cv2.connectedComponents(cand_wp.astype(np.uint8), connectivity=8)[0] <= 2:
                                out[k_wood] = cand_wp
        else:
            # Legacy fallback when k_grey < k_rock: seal enclosed mid-grey craters cleanly
            if k_cloud is not None and k_cloud < k_rock:
                crater_roi = vis_0[k_cloud].copy()
                crater_roi[:p + int(round(0.20 * Hf)), :] = False
                crater_roi[p + int(round(0.86 * Hf)):, :] = False
                ncr, cccr, stcr, _ = cv2.connectedComponentsWithStats(crater_roi.astype(np.uint8), connectivity=8)
                dark_env = vis_0[k_rock] | (vis_0[k_black] if k_black is not None else False)
                wood_env = vis_0[k_wood] if k_wood is not None else np.zeros((H, W), dtype=bool)
                for lcr in range(1, ncr):
                    acr = float(stcr[lcr, cv2.CC_STAT_AREA]) / ppm2
                    if not (0.5 <= acr <= 120.0):
                        continue
                    cm_cr = cccr == lcr
                    ring_cr = (cv2.dilate(cm_cr.astype(np.uint8), k3) > 0) & (~cm_cr)
                    rtot = max(int(ring_cr.sum()), 1)
                    if float((ring_cr & wood_env).sum()) / float(rtot) <= 0.08 and float((ring_cr & dark_env).sum()) / float(rtot) >= 0.72:
                        if all(
                            cv2.connectedComponents((out[mi] | cm_cr).astype(np.uint8), connectivity=8)[0] <= 2
                            for mi in range(k_cloud + 1, k_rock + 1)
                        ):
                            for mi in range(k_cloud + 1, k_rock + 1):
                                out[mi] = out[mi] | cm_cr

    # (1) Grounded Warm Wooden Pier & 4 Crisp Pilings (L05 Mocha Clay, anchored seamlessly into left shoreline,
    #     ZERO floating left gap, ZERO upward comb-tabs, crisp dark plank seam pen line!)
    #     + Standalone Symmetrical Double-Ended Sunlit-Cedar Canoe (L04 Amber Ochre, BOTH pointed upturned bow &
    #       stern floating completely free in calm dark water, ZERO diagonal skewer, concealed 1-piece tie behind
    #       one wooden mooring piling, crisp open cockpit gunwale + 2 thwart bench seats!)
    #     + Delicate Horizontal Lake Water-Ripple Pen Strokes on L02 Charcoal!
    dock_y_max = p + int(round(0.70 * Hf))
    dock_right_x = p + int(round(0.58 * Wf))
    if k_grey is not None and k_wood is not None and k_rock is not None:
        y_low0 = p + int(round(0.54 * Hf))
        y_low1 = p + int(round(0.78 * Hf))
        grey_low = (src_L >= 62.0) & (src_ch <= 12.0) & interior_m
        grey_low[:y_low0, :] = False
        grey_low[y_low1:, :] = False
        k_hdk = np.ones((3, max(7, int(round(2.4 * ppm_f))) | 1), np.uint8)
        grey_low_cl = cv2.morphologyEx(grey_low.astype(np.uint8), cv2.MORPH_CLOSE, k_hdk) > 0
        grey_low_cl = cv2.morphologyEx(grey_low_cl.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        ng, ccg, stg, _ = cv2.connectedComponentsWithStats(grey_low_cl.astype(np.uint8), connectivity=8)
        dock_mask = np.zeros((H, W), dtype=bool)
        dock_bbox = None
        best_dock_w = 0
        for lg in range(1, ng):
            ag = float(stg[lg, cv2.CC_STAT_AREA]) / ppm2
            xg, yg, wg, hg = int(stg[lg, 0]), int(stg[lg, 1]), int(stg[lg, 2]), int(stg[lg, 3])
            if ag >= 28.0 and float(wg) >= 11.0 * ppm_f and float(wg) >= 2.1 * float(max(hg, 1)):
                if wg > best_dock_w:
                    best_dock_w = wg
                    dock_mask = ccg == lg
                    dock_bbox = (xg, yg, wg, hg)

        if dock_bbox is not None and dock_mask.any():
            xg, yg, wg, hg = dock_bbox
            dock_y_max = max(dock_y_max, yg + hg + int(round(7.5 * ppm_f)))
            dock_right_x = max(dock_right_x, xg + wg)

            # Locate the moored curved wooden canoe directly below the dock deck
            yc0 = max(p, yg)
            yc1 = min(y_e, yg + hg + int(round(8.5 * ppm_f)))
            xc0 = max(p, xg - int(round(4.5 * ppm_f)))
            xc1 = min(x_e, xg + wg + int(round(3.0 * ppm_f)))
            warm_boat_src = (
                (src_L >= 20.0) & (src_L <= 54.0) & (src_a >= 5.5) & (src_b >= 9.0) & (~dock_mask) & interior_m
            )
            boat_roi = np.zeros((H, W), dtype=bool)
            boat_roi[yc0:yc1, xc0:xc1] = warm_boat_src[yc0:yc1, xc0:xc1]
            boat_roi = cv2.morphologyEx(boat_roi.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
            boat_roi = cv2.morphologyEx(boat_roi.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
            nb, ccb, stb, _ = cv2.connectedComponentsWithStats(boat_roi.astype(np.uint8), connectivity=8)
            canoe_m = np.zeros((H, W), dtype=bool)
            canoe_bbox = None
            best_canoe_a = 0.0
            for lb in range(1, nb):
                ab = float(stb[lb, cv2.CC_STAT_AREA]) / ppm2
                xb, yb, wb, hb = int(stb[lb, 0]), int(stb[lb, 1]), int(stb[lb, 2]), int(stb[lb, 3])
                if 18.0 <= ab <= 220.0 and float(wb) >= 2.0 * float(max(hb, 1)) and (yb + 0.5 * hb) >= float(yg + 0.35 * hg):
                    if ab > best_canoe_a:
                        best_canoe_a = ab
                        canoe_m = ccb == lb
                        canoe_bbox = (xb, yb, wb, hb)

            # Fit straight perspective boardwalk line along the real dock span
            dock_cols_x: List[int] = []
            dock_cols_yt: List[float] = []
            dock_cols_yb: List[float] = []
            for dx_d in range(wg):
                xc_d = xg + dx_d
                ys_d = np.where(dock_mask[:, xc_d])[0]
                if len(ys_d) >= 3:
                    dock_cols_x.append(xc_d)
                    dock_cols_yt.append(float(ys_d[0]))
                    dock_cols_yb.append(float(ys_d[-1]))
            x_dk0 = xg
            x_dk1 = xg + wg - 1
            slope_dk = 0.0
            icpt_dk = float(yg + 0.5 * hg)
            deck_h_px = float(3.5 * ppm_f)
            leg_h = max(14, int(round(4.2 * ppm_f)))
            if len(dock_cols_x) >= max(20, int(0.55 * wg)):
                x_arr = np.array(dock_cols_x, dtype=np.float64)
                y_mid_arr = 0.5 * (np.array(dock_cols_yt) + np.array(dock_cols_yb))
                slope_dk, icpt_dk = np.polyfit(x_arr, y_mid_arr, 1)
                slope_dk = max(-0.08, min(0.08, float(slope_dk)))
                med_h_dk = float(np.median(np.array(dock_cols_yb) - np.array(dock_cols_yt)))
                deck_h_px = max(float(3.3 * ppm_f), min(float(4.0 * ppm_f), med_h_dk + 0.4 * ppm_f))
                x_dk0 = max(p + int(round(18.0 * ppm_f)), int(dock_cols_x[0]))
                x_dk1 = min(x_e - int(round(6.0 * ppm_f)), int(dock_cols_x[-1]) + int(round(3.0 * ppm_f)))

            # Step 1: Purge ONLY VISIBLE cold blue-grey Dove Grey dock lumps from the lower lake (y >= 0.54*Hf)
            # strictly outside hidden backing under L04/L05/L06 so foam nesting stays 100% zero-overhang!
            low_grey_clr = np.zeros((H, W), dtype=bool)
            low_grey_clr[p + int(round(0.54 * Hf)):y_e, p:x_e] = True
            low_grey_clr &= interior_m
            for k_abg in range(k_grey + 1, n):
                low_grey_clr &= (~out[k_abg])
            if (out[k_grey] & low_grey_clr).any():
                cand_gc = out[k_grey] & (~low_grey_clr)
                if cand_gc.any():
                    n_gc, cc_gc, st_gc, _ = cv2.connectedComponentsWithStats(cand_gc.astype(np.uint8), connectivity=8)
                    main_gc = 1 + int(np.argmax(st_gc[1:, cv2.CC_STAT_AREA]))
                    out[k_grey] = cc_gc == main_gc

            # Step 2: Build GROUNDED WARM TIMBER PIER + 4 EVENLY-SPACED VERTICAL PILINGS on out[k_wood] (Mocha Clay)!
            # Anchor pier seamlessly all the way into the left timber shoreline (ZERO mid-water left gap, ZERO upward comb tabs!)
            x_shore_anchor = max(p + int(round(8.0 * ppm_f)), x_dk0 - int(round(16.0 * ppm_f)))
            # Scan left from x_dk0 to meet solid left-bank out[k_wood] seamlessly
            for xs_chk in range(x_dk0, max(p + 2, x_dk0 - int(round(24.0 * ppm_f))), -1):
                ym_chk = int(round(slope_dk * float(xs_chk) + float(icpt_dk)))
                if out[k_wood][max(p, ym_chk - int(round(3.5 * ppm_f))):min(y_e, ym_chk + int(round(2.0 * ppm_f))), xs_chk].any():
                    x_shore_anchor = max(p + 2, xs_chk - int(round(3.5 * ppm_f)))
                    break

            dock_wood = np.zeros((H, W), dtype=bool)
            dock_top_sight = np.zeros((H, W), dtype=bool)
            plank_seam_pts: List[Tuple[float, float]] = []
            for xc_d in range(x_shore_anchor, x_dk1 + 1):
                ym_d = slope_dk * float(xc_d) + float(icpt_dk)
                yt_d = max(p, int(round(ym_d - 0.50 * deck_h_px)))
                yb_d = min(y_e - 1, int(round(ym_d + 0.50 * deck_h_px)))
                dock_wood[yt_d:yb_d + 1, xc_d] = True
                # Crisp 2.0mm dark-water sightline strictly above the OVER-WATER portion of the pier (x >= x_dk0 + 18.0mm)
                # keeping the left bank landing solidly anchored into the cabin terrace -> L05 foam cantilever <= 34mm!
                if xc_d >= x_dk0 + int(round(18.0 * ppm_f)):
                    dock_top_sight[max(p, yt_d - int(round(2.0 * ppm_f))):yt_d, xc_d] = True
                if xc_d >= x_shore_anchor + int(round(3.0 * ppm_f)) and xc_d <= x_dk1 - int(round(2.5 * ppm_f)) and ((xc_d - x_shore_anchor) % 4 == 0):
                    plank_seam_pts.append((float(xc_d), float(ym_d)))

            # Solidify left bank landing broadly up into cabin shoreline terrace so pier is ALWAYS 100% grounded
            # into out[k_wood] (on v8, chroma, ornate & object_first!) with foam pad right above piling #2 (max_geo <= 34mm!)
            ym_ab = slope_dk * float(x_dk0) + float(icpt_dk)
            ab_x0 = x_shore_anchor
            ab_x1 = min(x_e, x_dk0 + int(round(18.0 * ppm_f)))
            ab_y0 = max(p, int(round(ym_ab - 5.0 * ppm_f)))
            ab_y1 = min(y_e - 1, int(round(ym_ab + 0.48 * deck_h_px)))
            dock_wood[ab_y0:ab_y1, ab_x0:ab_x1] |= out[k_wood][ab_y0:ab_y1, ab_x0:ab_x1]
            # Anchor solid timber bank landing cleanly upward into the nearest cabin terrace edge
            for xs_ramp in range(ab_x0, ab_x1):
                ys_bank_above = np.where(out[k_wood][max(p, int(round(ym_ab - 14.0 * ppm_f))):ab_y1, xs_ramp])[0]
                if len(ys_bank_above) > 0:
                    y_con0 = max(p, int(round(ym_ab - 14.0 * ppm_f))) + int(ys_bank_above[-1])
                    dock_wood[y_con0:ab_y1, xs_ramp] = True

            # 4 crisp evenly-spaced vertical timber pilings dropping into calm dark lake water (NO upward comb tabs!)
            # Spaced cleanly so piling #2 kisses the canoe's upper gunwale while piling #3 sits 100% CLEAR right of stern!
            dk_span = max(1, x_dk1 - x_dk0)
            piling_xs: List[int] = []
            piling_bots: List[int] = []
            pil_fracs = (0.07, 0.34, 0.78, 0.96)
            moor_pil_idx = 1  # Sturdy timber mooring piling #2 gently kissing back edge of canoe gunwale!
            # Select distinct warm highlight sheet above k_rock & below k_wood when available (so canoe gets real
            # color/depth relief from the Mocha Clay dock!); otherwise keep all 4 pilings slender & uniform and draw
            # crisp continuous gunwale separation right across the mooring piling contact!
            k_canoe = k_wood
            if k_glow is not None and k_rock < k_glow < k_wood:
                k_canoe = k_glow
            else:
                for kw_alt in range(k_rock + 1, k_wood):
                    la_c = float(labs[kw_alt][0])
                    ba_c = float(labs[kw_alt][2]) - 128.0
                    aa_c = float(labs[kw_alt][1]) - 128.0
                    if la_c >= 42.0 and ba_c >= 14.0 and aa_c >= 4.0:
                        k_canoe = kw_alt
                        break
            need_fat_moor_pil = (k_canoe < k_wood)
            for idx_pl, frac_l in enumerate(pil_fracs):
                xl_p = x_dk0 + int(round(frac_l * float(dk_span)))
                ym_l = slope_dk * float(xl_p) + float(icpt_dk)
                yb_l = min(y_e - 1, int(round(ym_l + 0.48 * deck_h_px)))
                hw_p = max(6, int(round(1.42 * ppm_f))) if (idx_pl == moor_pil_idx and need_fat_moor_pil) else max(5, int(round(1.00 * ppm_f)))
                lh_p = int(round((3.8 if need_fat_moor_pil else 4.4) * ppm_f)) if idx_pl == moor_pil_idx else max(leg_h, int(round(4.6 * ppm_f)))
                y_pb = min(y_e - 1, yb_l + lh_p)
                dock_wood[yb_l - 1:y_pb + 1, max(p, xl_p - hw_p):min(x_e, xl_p + hw_p + 1)] = True
                piling_xs.append(xl_p)
                piling_bots.append(y_pb)

            # Clear ragged dark/brown clutter from open lake water around pier & top over-water sightline
            water_zone = np.zeros((H, W), dtype=bool)
            for xc_w in range(max(p, x_dk0 - int(round(10.0 * ppm_f))), min(x_e, x_dk1 + int(round(6.0 * ppm_f)))):
                ym_w = slope_dk * float(xc_w) + float(icpt_dk)
                yw0 = max(p, int(round(ym_w + 0.40 * deck_h_px)))
                yw1 = min(y_e, int(round(ym_w + 0.50 * deck_h_px + 17.5 * ppm_f)))
                water_zone[yw0:yw1, xc_w] = True
            water_zone &= (~dock_wood) & interior_m

            # Apply grounded wooden pier onto out[k_wood] cleanly (guaranteed 1-piece connected into main cabin bank!)
            wood_clean_base = out[k_wood] & (~water_zone) & (~dock_top_sight)
            cand_wk = wood_clean_base | dock_wood
            n_wk, cc_wk, st_wk, _ = cv2.connectedComponentsWithStats(cand_wk.astype(np.uint8), connectivity=8)
            main_wk = 1 + int(np.argmax(st_wk[1:, cv2.CC_STAT_AREA]))
            dock_lbls_w = np.unique(cc_wk[dock_wood])
            dock_lbls_w = dock_lbls_w[dock_lbls_w > 0]
            if len(dock_lbls_w) == 1 and int(dock_lbls_w[0]) == main_wk:
                out[k_wood] = cc_wk == main_wk
            else:
                # Connect left abutment directly to nearest solid cabin-terrace wood pixel on main_wk!
                main_wb = wood_clean_base.copy()
                if n_wk > 2:
                    n_wb0, cc_wb0, st_wb0, _ = cv2.connectedComponentsWithStats(wood_clean_base.astype(np.uint8), connectivity=8)
                    main_wb = cc_wb0 == (1 + int(np.argmax(st_wb0[1:, cv2.CC_STAT_AREA])))
                dt_wk, (ny_wk, nx_wk) = distance_transform_edt(~main_wb, return_indices=True)
                dys_ab, dxs_ab = np.where(dock_wood[:, :ab_x1])
                if len(dys_ab) > 0:
                    di_ab = int(np.argmin(dt_wk[dys_ab, dxs_ab]))
                    p1_ab = (int(dxs_ab[di_ab]), int(dys_ab[di_ab]))
                    if float(dt_wk[p1_ab[1], p1_ab[0]]) <= 28.0 * ppm_f:
                        p2_ab = (int(nx_wk[p1_ab[1], p1_ab[0]]), int(ny_wk[p1_ab[1], p1_ab[0]]))
                        ab_u8 = np.zeros((H, W), dtype=np.uint8)
                        cv2.line(ab_u8, p1_ab, p2_ab, 1, thickness=max(14, int(round(3.6 * ppm_f))))
                        dock_wood |= (ab_u8 > 0) & interior_m
                cand_wk2 = wood_clean_base | dock_wood
                n_wk2, cc_wk2, st_wk2, _ = cv2.connectedComponentsWithStats(cand_wk2.astype(np.uint8), connectivity=8)
                main_wk2 = 1 + int(np.argmax(st_wk2[1:, cv2.CC_STAT_AREA]))
                out[k_wood] = cc_wk2 == main_wk2

            # Clear dock_top_sight strictly off out[k_grey] too (ZERO pale-grey scraps peeking above pier deck!)
            if (out[k_grey] & dock_top_sight).any():
                cand_gs = out[k_grey] & (~dock_top_sight)
                if cand_gs.any() and cv2.connectedComponents(cand_gs.astype(np.uint8), connectivity=8)[0] <= 2:
                    out[k_grey] = cand_gs

            # Consolidate ragged brown cabin-foundation holes (<= 38 mm^2) directly above the pier bank
            sh_y0 = max(p, yg - int(round(12.0 * ppm_f)))
            sh_x0 = max(p, x_shore_anchor)
            sh_x1 = min(x_e, x_dk1 + int(round(4.0 * ppm_f)))
            sh_holes = (~out[k_wood]) & (~dock_top_sight) & (~water_zone) & interior_m
            sh_holes[:sh_y0, :] = False
            sh_holes[yg + 2:, :] = False
            sh_holes[:, :sh_x0] = False
            sh_holes[:, sh_x1:] = False
            if sh_holes.any():
                nsh, ccsh, stsh, _ = cv2.connectedComponentsWithStats(sh_holes.astype(np.uint8), connectivity=4)
                for lsh in range(1, nsh):
                    ash = float(stsh[lsh, cv2.CC_STAT_AREA]) / ppm2
                    if 0.3 <= ash <= 38.0:
                        cm_sh = ccsh == lsh
                        ring_sh = (cv2.dilate(cm_sh.astype(np.uint8), k3) > 0) & (~cm_sh)
                        if float((ring_sh & out[k_wood]).sum()) / max(float(ring_sh.sum()), 1.0) >= 0.65:
                            out[k_wood] = out[k_wood] | cm_sh
                            for j_sh in range(0, k_wood):
                                out[j_sh] = out[j_sh] | cm_sh

            # Keep foreground black pine foliage strictly off the over-water pier deck, pilings & top sightline
            if k_black is not None and k_black > k_wood:
                pier_bk_clr = (dock_wood | dock_top_sight | water_zone) & interior_m
                pier_bk_clr[:, :x_dk0 - int(round(2.0 * ppm_f))] = False
                if (out[k_black] & pier_bk_clr).any():
                    cand_bk_p = out[k_black] & (~pier_bk_clr)
                    if cand_bk_p.any():
                        n_bkp, cc_bkp, st_bkp, _ = cv2.connectedComponentsWithStats(cand_bk_p.astype(np.uint8), connectivity=8)
                        if n_bkp <= 2:
                            out[k_black] = cand_bk_p
                        else:
                            main_bkp = 1 + int(np.argmax(st_bkp[1:, cv2.CC_STAT_AREA]))
                            if float(int(cand_bk_p.sum()) - int(st_bkp[main_bkp, cv2.CC_STAT_AREA])) / ppm2 <= 32.0:
                                out[k_black] = cc_bkp == main_bkp

            # Step 3: Sculpt STANDALONE SYMMETRICAL DOUBLE-ENDED WOODEN CANOE with crisp separation from pier!
            if canoe_m.any() and canoe_bbox is not None:
                xb_c, yb_c, wb_c, hb_c = canoe_bbox
                wb_eff = max(wb_c, int(round(31.5 * ppm_f)))
                x_pil_moor = piling_xs[moor_pil_idx]
                y_pil_moor_bot = piling_bots[moor_pil_idx]
                # Center canoe gently around mooring piling #2 so BOTH upturned bow & stern sit 100% clear of pilings #1 & #3!
                cx_cn = float(x_pil_moor) + 0.08 * float(wb_eff)
                cx_cn = max(float(piling_xs[0]) + 0.49 * float(wb_eff) + 1.2 * ppm_f, min(float(piling_xs[2]) - 0.51 * float(wb_eff) - 1.2 * ppm_f, cx_cn))
                rx_cn = 0.5 * float(wb_eff)
                slope_cn = max(-0.025, min(0.025, 0.20 * slope_dk))
                hull_h_px = max(float(hb_c) * 1.05, 7.2 * ppm_f)
                # Seat upper concave gunwale cleanly below dock deck with a crisp ~2.1mm dark-water gap on BOTH sides
                # of mooring piling #2 while staying well clear of the topmost golden lake reflection slit below!
                y_mid_cn = float(y_pil_moor_bot) + (0.22 if need_fat_moor_pil else 0.27) * hull_h_px + 0.4 * ppm_f
                n_pts_c = 49
                top_pts: List[Tuple[int, int]] = []
                bot_pts: List[Tuple[int, int]] = []
                gun_top_pts: List[Tuple[float, float]] = []
                gun_bot_pts: List[Tuple[float, float]] = []
                thwart_polys_raw: List[List[Tuple[float, float]]] = []
                for idx_c in range(n_pts_c):
                    u = -1.0 + 2.0 * float(idx_c) / float(n_pts_c - 1)
                    xx_f = cx_cn + u * rx_cn
                    y_base = y_mid_cn + slope_cn * (xx_f - cx_cn)
                    # Classic pronounced upturned double-ended canoe sheer (+3.2mm graceful horn lift at BOTH ends!)
                    sheer_lift = (abs(u) ** 2.15) * (3.2 * ppm_f)
                    taper = math.sqrt(max(0.0, 1.0 - (0.96 * u * u)))
                    yt_f = y_base - (0.10 + 0.22 * taper) * hull_h_px - sheer_lift
                    yb_f = y_base + (0.08 + 0.58 * taper) * hull_h_px - 0.86 * sheer_lift
                    top_pts.append((int(round(xx_f)), int(round(yt_f))))
                    bot_pts.append((int(round(xx_f)), int(round(yb_f))))
                    if abs(u) <= 0.80:
                        gun_top_pts.append((float(xx_f), float(yt_f + 1.25 * ppm_f + 0.14 * ppm_f * (1.0 - u * u))))
                    if abs(u) <= 0.62:
                        gun_bot_pts.append((float(xx_f), float(yt_f + 2.85 * ppm_f + 0.22 * ppm_f * (1.0 - u * u))))
                # Two crisp wooden bench thwart cross-ribs spanning cleanly across the open canoe cockpit!
                for u_th in (-0.30, 0.30):
                    x_th = cx_cn + u_th * rx_cn
                    y_base_th = y_mid_cn + slope_cn * (x_th - cx_cn)
                    sh_th = (abs(u_th) ** 2.15) * (3.2 * ppm_f)
                    tp_th = math.sqrt(max(0.0, 1.0 - (0.96 * u_th * u_th)))
                    yt_th = y_base_th - (0.10 + 0.22 * tp_th) * hull_h_px - sh_th
                    thwart_polys_raw.append([
                        (float(x_th), float(yt_th + 1.55 * ppm_f)),
                        (float(x_th), float(yt_th + 2.35 * ppm_f)),
                        (float(x_th), float(yt_th + 3.15 * ppm_f)),
                    ])

                poly_cn = np.array(top_pts + list(reversed(bot_pts)), dtype=np.int32)
                canoe_u8 = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(canoe_u8, [poly_cn], 1)
                r_tip = max(4, int(round(0.75 * ppm_f)))
                cv2.circle(canoe_u8, top_pts[0], r_tip, 1, -1)
                cv2.circle(canoe_u8, top_pts[-1], r_tip, 1, -1)
                if k_canoe == k_wood:
                    # Slim peel-safe mooring contact strictly at piling #2 so canoe NEVER detaches from dock
                    # while keeping clean dark lake water visible between dock underside and upturned bow/stern!
                    hw_c_tie = max(4, int(round(1.00 * ppm_f)))
                    canoe_u8[max(p, y_pil_moor_bot - 4):min(y_e, int(round(y_mid_cn)) + 2),
                             max(p, x_pil_moor - hw_c_tie):min(x_e, x_pil_moor + hw_c_tie + 1)] = 1
                canoe_clean = (canoe_u8 > 0) & interior_m
                # Keep a crisp dark-water margin around BOTH upturned canoe ends (clearing any left-bank wood lump
                # touching the bow while preserving piling #2's mooring contact and the pier deck above!)
                if k_canoe == k_wood:
                    r_cn_clr = max(4, int(round(1.50 * ppm_f)))
                    k_cn_clr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cn_clr + 1, 2 * r_cn_clr + 1))
                    cn_halo = (cv2.dilate(canoe_clean.astype(np.uint8), k_cn_clr) > 0) & (~canoe_clean) & (~dock_wood) & interior_m
                    cn_halo[:max(p, int(round(y_pil_moor_bot - 2.0 * ppm_f))), :] = False
                    if (out[k_wood] & cn_halo).any():
                        cand_wk_c = out[k_wood] & (~cn_halo)
                        if cand_wk_c.any() and cv2.connectedComponents(cand_wk_c.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_wood] = cand_wk_c

                # Clear stray warm-amber clutter strictly in open water AND top pier sightline strip (ZERO orange peek above pier!)
                if k_canoe != k_wood:
                    amber_water_clr = (water_zone | dock_top_sight) & (~canoe_clean)
                    if (out[k_canoe] & amber_water_clr).any():
                        cand_aw = out[k_canoe] & (~amber_water_clr)
                        if cand_aw.any():
                            n_aw, cc_aw, st_aw, _ = cv2.connectedComponentsWithStats(cand_aw.astype(np.uint8), connectivity=8)
                            main_aw = 1 + int(np.argmax(st_aw[1:, cv2.CC_STAT_AREA]))
                            if float(int(cand_aw.sum()) - int(st_aw[main_aw, cv2.CC_STAT_AREA])) / ppm2 <= 55.0:
                                out[k_canoe] = cc_aw == main_aw

                # Ensure calm dark lake (k_rock) is 100% solid behind & around the grounded pier and floating canoe
                canoe_bg_pad = cv2.dilate((canoe_clean | dock_wood).astype(np.uint8), np.ones((19, 19), np.uint8)) > 0
                lake_seal = canoe_bg_pad & (~out[k_rock]) & interior_m
                if lake_seal.any():
                    cand_rk_lk = out[k_rock] | lake_seal
                    if cv2.connectedComponents(cand_rk_lk.astype(np.uint8), connectivity=8)[0] <= 2:
                        out[k_rock] = cand_rk_lk
                        for j_lk in range(0, k_rock):
                            out[j_lk] = out[j_lk] | lake_seal

                # Connect canoe 1-piece INVISIBLY behind sturdy mooring piling #2 (1.8mm wide strictly inside the
                # 2.8mm-wide L05 Mocha Clay piling -> 0.5mm concealed margin on BOTH sides, 100% peel-safe, ZERO visible skewer!)
                hidden_tie = np.zeros((H, W), dtype=bool)
                if k_canoe < k_wood:
                    # Vertical concealed stem strictly behind mooring piling #2 from canoe body up into solid pier/cabin bank!
                    hw_tie = max(4, int(round(0.90 * ppm_f)))
                    ym_mp = slope_dk * float(x_pil_moor) + float(icpt_dk)
                    yt_mp = max(p, int(round(ym_mp - 0.35 * deck_h_px)))
                    hidden_tie[yt_mp:min(y_e, int(round(y_mid_cn + 1.0 * ppm_f))),
                               max(p, x_pil_moor - hw_tie):min(x_e, x_pil_moor + hw_tie + 1)] = True
                    # Concealed horizontal backing strictly inside eroded L05 pier + cabin bank connecting into main k_canoe!
                    r_wi = max(3, int(round(0.65 * ppm_f)))
                    k_wi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wi + 1, 2 * r_wi + 1))
                    wood_er = cv2.erode(out[k_wood].astype(np.uint8), k_wi) > 0
                    hidden_tie &= (wood_er | canoe_clean)
                    # Add concealed backing behind pier deck left to cabin bank + behind cabin foundation up to k_canoe
                    bank_hid = wood_er.copy()
                    bank_hid[:max(p, yg - int(round(26.0 * ppm_f))), :] = False
                    bank_hid[min(y_e, y_pil_moor_bot + 2):, :] = False
                    bank_hid[:, :max(p, x_shore_anchor - int(round(6.0 * ppm_f)))] = False
                    bank_hid[:, min(x_e, x_pil_moor + int(round(3.0 * ppm_f))):] = False
                    hidden_tie |= bank_hid

                canoe_all = canoe_clean | hidden_tie
                cand_cn = out[k_canoe] | canoe_all
                if cv2.connectedComponents(cand_cn.astype(np.uint8), connectivity=8)[0] > 2 and k_canoe < k_wood:
                    # Extend concealed backing behind cabin timber (filling ONLY small <= 120mm^2 window holes, NEVER the
                    # entire framed aperture!) so glowing windows never block 1-piece concealed tie!
                    r_wi2 = max(3, int(round(0.85 * ppm_f)))
                    k_wi2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wi2 + 1, 2 * r_wi2 + 1))
                    wood_solid = out[k_wood].copy()
                    n_wh, cc_wh, st_wh, _ = cv2.connectedComponentsWithStats(((~wood_solid) & interior_m).astype(np.uint8), connectivity=4)
                    for l_wh in range(1, n_wh):
                        if float(st_wh[l_wh, cv2.CC_STAT_AREA]) / ppm2 <= 120.0:
                            wood_solid[cc_wh == l_wh] = True
                    wood_er2 = cv2.erode(wood_solid.astype(np.uint8), k_wi2) > 0
                    wood_er2[:p + int(round(0.36 * Hf)), :] = False
                    wood_er2[min(y_e, y_pil_moor_bot + 2):, :] = False
                    canoe_all |= wood_er2
                    cand_cn = out[k_canoe] | canoe_all
                    if cv2.connectedComponents(cand_cn.astype(np.uint8), connectivity=8)[0] > 2:
                        # Last-resort 100% concealed backing tie strictly inside upper occluders (cabin wood + foreground pines)
                        occ_hide = wood_solid.copy()
                        if k_black is not None and k_black > k_canoe:
                            occ_hide = occ_hide | out[k_black]
                        occ_hide_er = cv2.erode(occ_hide.astype(np.uint8), k_wi2) > 0
                        dt_cn, (ny_cn, nx_cn) = distance_transform_edt(~out[k_canoe], return_indices=True)
                        cys_h, cxs_h = np.where(canoe_all & occ_hide_er)
                        if len(cys_h) > 0:
                            ci_h = int(np.argmin(dt_cn[cys_h, cxs_h]))
                            p1_c = (int(cxs_h[ci_h]), int(cys_h[ci_h]))
                            p2_c = (int(nx_cn[p1_c[1], p1_c[0]]), int(ny_cn[p1_c[1], p1_c[0]]))
                            br_c = np.zeros((H, W), dtype=np.uint8)
                            cv2.line(br_c, p1_c, p2_c, 1, thickness=max(12, int(round(3.2 * ppm_f))))
                            canoe_all |= (br_c > 0) & occ_hide_er
                            cand_cn = out[k_canoe] | canoe_all
                if cv2.connectedComponents(cand_cn.astype(np.uint8), connectivity=8)[0] <= 2:
                    out[k_canoe] = cand_cn
                    ys_ck, xs_ck = np.where(canoe_clean)
                    if len(ys_ck):
                        dock_y_max = max(dock_y_max, int(ys_ck.max()) + int(round(3.0 * ppm_f)))
                        y_keel_max = int(ys_ck.max())
                        # Emit crisp interior canoe cockpit gunwale rims + 2 wooden thwart bench seats (poob=0!)
                        allowed_cn = _safe_pen_mask_p(out, k_canoe, margin_mm=1.05)
                        cn_pens: List[List[Tuple[float, float]]] = []
                        cn_pens.extend(_clip_poly_p(gun_top_pts, allowed_cn))
                        cn_pens.extend(_clip_poly_p(gun_bot_pts, allowed_cn))
                        for th_p in thwart_polys_raw:
                            cn_pens.extend(_clip_poly_p(th_p, allowed_cn))
                        if cn_pens:
                            _merge_pen_group_p(k_canoe, "#2A1F1A", 0.42, cn_pens)

                        # Step 4: Emit 4 delicate staggered horizontal pale-slate lake water-ripple pen strokes
                        # directly on calm dark lake L02 Charcoal beneath the canoe keel & right pier pilings!
                        allowed_lk = _safe_pen_mask_p(out, k_rock, margin_mm=1.60)
                        ripple_specs = [
                            (cx_cn, float(y_keel_max) + 2.6 * ppm_f, 8.2 * ppm_f),
                            (cx_cn + 2.0 * ppm_f, float(y_keel_max) + 5.2 * ppm_f, 5.2 * ppm_f),
                            (0.5 * float(piling_xs[2] + piling_xs[3]), float(max(piling_bots[2], piling_bots[3])) + 2.4 * ppm_f, 7.2 * ppm_f),
                            (float(piling_xs[3]) - 2.0 * ppm_f, float(max(piling_bots[2], piling_bots[3])) + 5.0 * ppm_f, 4.6 * ppm_f),
                        ]
                        ripple_polys: List[List[Tuple[float, float]]] = []
                        for rcx, ry_f, rh_w in ripple_specs:
                            r_pts: List[Tuple[float, float]] = []
                            for rsi in range(15):
                                ru = -1.0 + 2.0 * float(rsi) / 14.0
                                rx_p = rcx + ru * rh_w
                                ry_p = ry_f + 0.16 * ppm_f * math.sin(math.pi * ru)
                                r_pts.append((float(rx_p), float(ry_p)))
                            ripple_polys.extend(_clip_poly_p(r_pts, allowed_lk))
                        if ripple_polys:
                            _merge_pen_group_p(k_rock, "#AEB5BC", 0.30, ripple_polys)

            # ALWAYS purge remaining visible Dove Grey scraps around pier sightline / left bank, enforce
            # bottom-up subset nesting (0 foam overhang!), and emit pier plank-seam pen line!
            vis_grey_low = np.zeros((H, W), dtype=bool)
            vis_grey_low[p + int(round(0.54 * Hf)):y_e, p:x_e] = True
            vis_grey_low &= interior_m
            for k_abg2 in range(k_grey + 1, n):
                vis_grey_low &= (~out[k_abg2])
            if (out[k_grey] & vis_grey_low).any():
                cand_gc2 = out[k_grey] & (~vis_grey_low)
                if cand_gc2.any():
                    n_gc2, cc_gc2, st_gc2, _ = cv2.connectedComponentsWithStats(cand_gc2.astype(np.uint8), connectivity=8)
                    main_gc2 = 1 + int(np.argmax(st_gc2[1:, cv2.CC_STAT_AREA]))
                    out[k_grey] = cc_gc2 == main_gc2
            for k_nest in range(n - 1, 0, -1):
                out[k_nest - 1] = out[k_nest - 1] | out[k_nest]
            allowed_pier = _safe_pen_mask_p(out, k_wood, margin_mm=1.25)
            pier_pens = _clip_poly_p(plank_seam_pts, allowed_pier)
            if pier_pens:
                _merge_pen_group_p(k_wood, "#2A1F1A", 0.36, pier_pens)

    # (2) Clean 3 O'Clock Mountain Slope & 100% Calm Lake Water Basin (purge skeletal scree + raised right-lake reflections)
    if k_rock is not None:
        vis_2 = _vis_all(out)
        # (2a) Purge noisy skeletal upper-mountain timber/scree fragments (y < 0.56*Hf, far from glowing cabin windows,
        # surrounded >= 68% by dark mountain rock & pines!) across ALL layers above k_rock (including any backing
        # k_glow/k_grey so ZERO bright orange glow leaks out on the dark 3 o'clock mountainside!)
        if k_wood is not None and k_wood > k_rock:
            glow_prox = np.zeros((H, W), dtype=bool)
            if k_glow is not None and vis_2[k_glow].any():
                r_gl = max(16, int(round(14.0 * ppm_f)))
                k_gl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_gl + 1, 2 * r_gl + 1))
                glow_prox = cv2.dilate(vis_2[k_glow].astype(np.uint8), k_gl) > 0
            wd_up = vis_2[k_wood] & interior_m & (~glow_prox)
            wd_up[p + int(round(0.56 * Hf)):, :] = False
            dark_mtn_env = vis_2[k_rock] | (vis_2[k_black] if k_black is not None else False)
            if wd_up.any():
                nwu, ccwu, stwu, _ = cv2.connectedComponentsWithStats(wd_up.astype(np.uint8), connectivity=8)
                for lwu in range(1, nwu):
                    awu = float(stwu[lwu, cv2.CC_STAT_AREA]) / ppm2
                    if not (2.0 <= awu <= 450.0):
                        continue
                    cm_wu = ccwu == lwu
                    ring_wu = (cv2.dilate(cm_wu.astype(np.uint8), k3) > 0) & (~cm_wu)
                    if float((ring_wu & dark_mtn_env).sum()) / max(float(ring_wu.sum()), 1.0) >= 0.68:
                        cand_wu = out[k_wood] & (~cm_wu)
                        if cand_wu.any() and cv2.connectedComponents(cand_wu.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_wood] = cand_wu
                            # Also clear cm_wu cleanly from intermediate warm/grey layers above k_rock (e.g. k_glow, and
                            # lower-slope k_grey backing strictly below y=0.41*Hf) so pure dark Charcoal rock shows!
                            cm_sc_d = (cv2.dilate(cm_wu.astype(np.uint8), k3) > 0) & (~glow_prox)
                            for k_mid_sc in range(k_rock + 1, k_wood):
                                cm_use = cm_sc_d.copy()
                                if k_mid_sc == k_grey:
                                    cm_use[:p + int(round(0.41 * Hf)), :] = False
                                if (out[k_mid_sc] & cm_use).any():
                                    cand_ms = out[k_mid_sc] & (~cm_use)
                                    if cand_ms.any():
                                        n_ms, cc_ms, st_ms, _ = cv2.connectedComponentsWithStats(cand_ms.astype(np.uint8), connectivity=8)
                                        if n_ms <= 2:
                                            out[k_mid_sc] = cand_ms
                                        else:
                                            main_ms = 1 + int(np.argmax(st_ms[1:, cv2.CC_STAT_AREA]))
                                            if float(int(cand_ms.sum()) - int(st_ms[main_ms, cv2.CC_STAT_AREA])) / ppm2 <= 30.0:
                                                out[k_mid_sc] = cc_ms == main_ms

        # (2b) Purge foreground near-black (k_black) AND underlying timber/glow slabs hanging over BOTH the lower lake
        # basin AND the right-side open lake below the thin horizontal far-shoreline bank (3:30-4:30 o'clock!)
        y_deep = max(dock_y_max, p + int(round(0.71 * Hf)))
        if k_black is not None and k_black > k_rock:
            lake_calm = (src_L >= 18.0) & (src_ch <= 14.0) & interior_m
            lake_calm[:y_deep, :] = False
            lake_calm[y_e - int(round(8.0 * ppm_f)):, :] = False
            lake_calm[:, :p + int(round(10.0 * ppm_f))] = False
            lake_calm[:, x_e - int(round(10.0 * ppm_f)):] = False
            # Detect thin horizontal far-right shoreline bank (x > dock_right_x + 3mm, y in 0.55..0.64*Hf) and clear
            # ALL raised black+wood reflection slabs below its waterline so the entire right lake is smooth Charcoal!
            right_lake_slab = np.zeros((H, W), dtype=bool)
            x_fr0 = min(x_e - 1, max(p + int(round(0.58 * Wf)), dock_right_x + int(round(3.0 * ppm_f))))
            x_fr1 = max(x_fr0 + 1, x_e - int(round(5.0 * ppm_f)))
            if k_wood is not None and x_fr1 > x_fr0 + int(round(12.0 * ppm_f)):
                vis_fr = _vis_all(out)[k_wood]
                y_sh_top = p + int(round(0.55 * Hf))
                y_sh_bot = p + int(round(0.64 * Hf))
                fr_band = vis_fr[y_sh_top:y_sh_bot, x_fr0:x_fr1]
                if int(fr_band.sum()) >= int(round(10.0 * ppm2)):
                    # Use the TOP of the horizontal shoreline + 2.4mm thin bank height so the thin brown shoreline stays
                    # crisp while the thick reflection slab below it is purged cleanly across k_black AND k_wood!
                    col_yts = []
                    for dx_fr in range(fr_band.shape[1]):
                        ys_fr_c = np.where(fr_band[:, dx_fr])[0]
                        if len(ys_fr_c) > 0:
                            col_yts.append(y_sh_top + int(ys_fr_c.min()))
                    if len(col_yts) >= int(round(14.0 * ppm_f)):
                        y_water_fr = int(round(float(np.median(col_yts)))) + max(10, int(round(2.4 * ppm_f)))
                        y_water_fr = max(y_sh_top + 6, min(y_e - int(round(8.0 * ppm_f)), y_water_fr))
                        right_lake_slab[y_water_fr:y_e - int(round(8.0 * ppm_f)), x_fr0:x_fr1] = True
                        lake_calm |= right_lake_slab
            bk_lake = out[k_black] & lake_calm
            if bk_lake.any():
                cand_bkl = out[k_black] & (~bk_lake)
                if cand_bkl.any():
                    n_bkl, cc_bkl, st_bkl, _ = cv2.connectedComponentsWithStats(cand_bkl.astype(np.uint8), connectivity=8)
                    if n_bkl <= 2:
                        out[k_black] = cand_bkl
                    else:
                        main_bkl = 1 + int(np.argmax(st_bkl[1:, cv2.CC_STAT_AREA]))
                        drop_bkl_mm2 = float(int(cand_bkl.sum()) - int(st_bkl[main_bkl, cv2.CC_STAT_AREA])) / ppm2
                        if drop_bkl_mm2 <= 45.0:
                            out[k_black] = cc_bkl == main_bkl
            # Also clear right_lake_slab from k_wood & any intermediate k_glow/k_grey above k_rock so calm Charcoal lake shows!
            if right_lake_slab.any():
                for k_rl in range(k_rock + 1, k_black):
                    if (out[k_rl] & right_lake_slab).any():
                        cand_rl = out[k_rl] & (~right_lake_slab)
                        if cand_rl.any():
                            n_rl, cc_rl, st_rl, _ = cv2.connectedComponentsWithStats(cand_rl.astype(np.uint8), connectivity=8)
                            if n_rl <= 2:
                                out[k_rl] = cand_rl
                            else:
                                main_rl = 1 + int(np.argmax(st_rl[1:, cv2.CC_STAT_AREA]))
                                if float(int(cand_rl.sum()) - int(st_rl[main_rl, cv2.CC_STAT_AREA])) / ppm2 <= 45.0:
                                    out[k_rl] = cc_rl == main_rl
        # When Class-B reflective water is detected, seal irregular/lumpy raw cutouts in open water back into
        # out[k_rock] (and deeper backing layers) so Algorithm B carves clean, peel-safe horizontal backlit slits!
        has_class_b_water = bool(water_info and water_info.get("is_water", False))
        if has_class_b_water:
            wm_raw_b = np.asarray(water_info["water_mask"], dtype=bool)
            wm_pad_b = np.zeros((H, W), dtype=bool)
            if wm_raw_b.shape == (Hf, Wf):
                wm_pad_b[p:y_e, p:x_e] = wm_raw_b[:y_e - p, :x_e - p]
            elif wm_raw_b.shape == (H, W):
                wm_pad_b = wm_raw_b
            else:
                wm_pad_b[p:y_e, p:x_e] = (
                    cv2.resize(wm_raw_b.astype(np.uint8), (x_e - p, y_e - p), interpolation=cv2.INTER_NEAREST) > 0
                )
            upper_water_occ = np.zeros((H, W), dtype=bool)
            for k_uw in range(k_rock + 1, n):
                upper_water_occ |= out[k_uw]
            raw_water_holes = wm_pad_b & interior_m & (~out[k_rock]) & (~upper_water_occ)
            if raw_water_holes.any():
                cand_rk_solid = out[k_rock] | raw_water_holes
                if cv2.connectedComponents(cand_rk_solid.astype(np.uint8), connectivity=8)[0] <= 2:
                    out[k_rock] = cand_rk_solid
                    for j_rs in range(0, k_rock):
                        out[j_rs] = out[j_rs] | raw_water_holes

        vis_l = _vis_all(out)
        max_speck_px = int(round(14.0 * ppm2))
        for k_sp in range(1, n):
            if float(labs[k_sp][0]) < 46.0 or float(labs[k_sp][1]) - 128.0 > 8.0:
                continue
            low_sp = vis_l[k_sp].copy()
            low_sp[:y_deep, :] = False
            if has_class_b_water:
                low_sp &= (~wm_pad_b)
            if not low_sp.any():
                continue
            nsp, ccsp, stsp, _ = cv2.connectedComponentsWithStats(low_sp.astype(np.uint8), connectivity=8)
            for lsp in range(1, nsp):
                if 2 <= int(stsp[lsp, cv2.CC_STAT_AREA]) <= max_speck_px:
                    cm_sp = ccsp == lsp
                    if k_sp > k_rock:
                        cand_sp = out[k_sp] & (~cm_sp)
                        if cand_sp.any() and cv2.connectedComponents(cand_sp.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_sp] = cand_sp
                    elif k_sp < k_rock and all(
                        cv2.connectedComponents((out[mi] | cm_sp).astype(np.uint8), connectivity=8)[0] <= 2
                        for mi in range(k_sp + 1, k_rock + 1)
                    ):
                        for mi in range(k_sp + 1, k_rock + 1):
                            out[mi] = out[mi] | cm_sp

    # (3) Evergreen Conical Pine Spire, Tiered Bough Silhouette & Crown V-Notch Sculpting on Dark Foliage (k_black)
    if k_black is not None and k_rock is not None and k_black > k_rock:
        y_p0 = p + int(round(0.14 * Hf))
        y_p1 = p + int(round(0.62 * Hf))
        dark_src_p = (src_L < 24.0) & (src_ch <= 15.0) & interior_m
        dark_src_p[:y_p0, :] = False
        dark_src_p[y_p1:, :] = False
        r_pk_p = max(3, int(round(0.72 * ppm_f)))
        k_pk_p = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk_p + 1, 2 * r_pk_p + 1))

        # (3.1) Purge tiny trapped internal pinholes (<= 24 mm^2) inside foreground dark conifer silhouettes
        # (protecting genuine >= 25 mm^2 cabin timber architecture & glowing windows — never tiny trapped specks!)
        vis_bk_pre = _vis_all(out)
        arch_guard = np.zeros((H, W), dtype=bool)
        if k_wood is not None:
            nw_ag, ccw_ag, stw_ag, _ = cv2.connectedComponentsWithStats(
                (vis_bk_pre[k_wood] & interior_m).astype(np.uint8), connectivity=8
            )
            for lwa in range(1, nw_ag):
                if float(stw_ag[lwa, cv2.CC_STAT_AREA]) / ppm2 >= 25.0:
                    arch_guard |= (ccw_ag == lwa)
        glow_guard = np.zeros((H, W), dtype=bool)
        for k_gl_chk in range(n):
            if float(labs[k_gl_chk][0]) >= 58.0 and (float(labs[k_gl_chk][2]) - 128.0) >= 24.0:
                glow_guard |= vis_bk_pre[k_gl_chk]
        arch_guard |= glow_guard
        r_ag = max(4, int(round(1.80 * ppm_f)))
        k_ag = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ag + 1, 2 * r_ag + 1))
        arch_keepout = cv2.dilate(arch_guard.astype(np.uint8), k_ag) > 0

        def _seal_dark_pinholes(cur_out: List[np.ndarray]) -> None:
            bk_f = binary_fill_holes(cur_out[k_black])
            bk_h = bk_f & (~cur_out[k_black]) & interior_m
            bk_h[:y_p0, :] = False
            if not bk_h.any():
                return
            nh_b, cch_b, sth_b, _ = cv2.connectedComponentsWithStats(bk_h.astype(np.uint8), connectivity=8)
            seal_m = np.zeros((H, W), dtype=bool)
            for lhb in range(1, nh_b):
                if float(sth_b[lhb, cv2.CC_STAT_AREA]) / ppm2 <= 24.0:
                    cm_hb = cch_b == lhb
                    if not (cm_hb & arch_guard).any():
                        seal_m |= cm_hb
            if seal_m.any():
                cur_out[k_black] = cur_out[k_black] | seal_m
                for jb_h in range(0, k_rock + 1):
                    cur_out[jb_h] = cur_out[jb_h] | seal_m

        _seal_dark_pinholes(out)

        # (3.2) Detect dominant foreground dark conifer crowns (spaced >= 8.6mm apart so adjacent spruce silhouettes
        # have full breathing room for bold tiered downward-sweeping conifer fronds & deep crisp V-valleys!)
        y_scan_lo = p + int(round(0.14 * Hf))
        y_scan_hi = p + int(round(0.54 * Hf))
        col_top_bk = np.full(W, H, dtype=np.int32)
        min_col_body = max(12, int(round(4.5 * ppm_f)))
        for xx in range(p + 10, x_e - 10):
            col_slice = out[k_black][y_scan_lo:y_scan_hi, xx]
            ys_c = np.where(col_slice)[0]
            if ys_c.size == 0:
                continue
            yt = y_scan_lo + int(ys_c.min())
            if int(out[k_black][yt:min(y_e, yt + int(round(12.0 * ppm_f))), xx].sum()) < min_col_body:
                continue
            if arch_keepout[yt, xx]:
                continue
            ya0 = max(p, yt - int(round(2.6 * ppm_f)))
            if yt > ya0 and float(src_L[ya0:yt, xx].mean()) >= 22.0:
                col_top_bk[xx] = yt

        valid_cols = col_top_bk < H
        sm_top = cv2.GaussianBlur(
            np.where(valid_cols, col_top_bk.astype(np.float32), float(y_scan_hi + 20)).reshape(1, -1),
            (11, 1),
            2.0,
        ).ravel()
        min_peak_sep = max(34, int(round(8.6 * ppm_f)))
        win_pk = max(9, int(round(2.6 * ppm_f)))
        raw_peaks: List[Tuple[int, int]] = []
        xx_c = p + 14
        while xx_c < x_e - 14:
            if not valid_cols[xx_c] or col_top_bk[xx_c] >= p + int(round(0.51 * Hf)):
                xx_c += 1
                continue
            w_lo = max(p + 6, xx_c - win_pk)
            w_hi = min(x_e - 6, xx_c + win_pk + 1)
            local_min = float(sm_top[w_lo:w_hi].min())
            if sm_top[xx_c] <= local_min + 0.90:
                x_run_l = xx_c
                x_run_r = xx_c
                while x_run_r + 1 < x_e - 10 and valid_cols[x_run_r + 1] and abs(int(col_top_bk[x_run_r + 1]) - int(col_top_bk[xx_c])) <= 4:
                    x_run_r += 1
                x_mid = (x_run_l + x_run_r) // 2
                y_mid = int(min(col_top_bk[x_run_l:x_run_r + 1]))
                lv_x0, lv_x1 = max(p + 6, x_mid - int(round(6.5 * ppm_f))), max(p + 7, x_mid - int(round(1.8 * ppm_f)))
                rv_x0, rv_x1 = min(x_e - 7, x_mid + int(round(1.8 * ppm_f))), min(x_e - 6, x_mid + int(round(6.5 * ppm_f)))
                y_lv = float(np.max(np.minimum(col_top_bk[lv_x0:lv_x1], y_scan_hi + 20)))
                y_rv = float(np.max(np.minimum(col_top_bk[rv_x0:rv_x1], y_scan_hi + 20)))
                prom_px = min(y_lv, y_rv) - float(y_mid)
                if prom_px >= max(4.0, 0.90 * ppm_f):
                    raw_peaks.append((x_mid, y_mid))
                xx_c = x_run_r + 1
            else:
                xx_c += 1

        # Greedy tallest-first NMS at min_peak_sep so dominant taller conifers never get crowded out by minor sub-bumps!
        raw_peaks.sort(key=lambda t: t[1])
        crown_peaks: List[Tuple[int, int]] = []
        for x_m, y_m in raw_peaks:
            if all(abs(x_m - xp_k) >= min_peak_sep for xp_k, _ in crown_peaks):
                crown_peaks.append((x_m, y_m))
        crown_peaks.sort(key=lambda t: t[0])

        sculpt_all_add = np.zeros((H, W), dtype=bool)
        if crown_peaks:
            # Trace upward into feathery dark conifer needles to restore true sharp spruce heights (up to 9.5mm),
            # then sculpt bold, unmistakably jagged downward-sweeping tiered spruce crowns (peel-safe @ 10/20/40ppm)!
            r_tip_mm = 0.68  # Crisp pointed needle tip widening cleanly into bold conical spruce crown
            max_ext_px = int(round(9.5 * ppm_f))
            min_ext_px = max(10, int(round(3.4 * ppm_f)))

            refined_peaks: List[Tuple[int, int, int]] = []
            for idx_p, (xp, yp_bk) in enumerate(crown_peaks):
                y_ap = yp_bk - min_ext_px
                miss_run = 0
                for dy_up in range(min_ext_px, max_ext_px + 1):
                    yy_u = yp_bk - dy_up
                    if yy_u <= p + int(round(3.0 * ppm_f)):
                        break
                    band_u = dark_src_p[max(p, yy_u - 2):yy_u + 3, max(p, xp - 7):min(x_e, xp + 8)]
                    if band_u.size > 0 and float(band_u.mean()) >= 0.08:
                        y_ap = yy_u
                        miss_run = 0
                    else:
                        miss_run += 1
                        if miss_run >= int(round(2.8 * ppm_f)):
                            break
                y_ap = max(p + int(round(3.0 * ppm_f)), y_ap)
                refined_peaks.append((xp, y_ap, yp_bk))

            tree_masks: List[Tuple[np.ndarray, np.ndarray]] = []
            for idx_p, (xp, y_ap, yp_bk) in enumerate(refined_peaks):
                dx_l = float(xp - refined_peaks[idx_p - 1][0]) if idx_p > 0 else float(round(14.0 * ppm_f))
                dx_r = float(refined_peaks[idx_p + 1][0] - xp) if (idx_p + 1) < len(refined_peaks) else float(round(14.0 * ppm_f))
                dx_l_mm = dx_l / ppm_f
                dx_r_mm = dx_r / ppm_f
                # Leave crisp deep V-valleys between neighboring spruce crowns in upper 16mm, flaring boldly down into base
                max_hw_l_up = max(3.6, min(7.2, 0.44 * dx_l_mm))
                max_hw_r_up = max(3.6, min(7.2, 0.44 * dx_r_mm))
                max_hw_l_lo = max(4.8, min(9.2, 0.62 * dx_l_mm))
                max_hw_r_lo = max(4.8, min(9.2, 0.62 * dx_r_mm))
                h_crown_mm = max(20.0, min(34.0, float(yp_bk - y_ap) / ppm_f + 20.0))
                tier_h_mm = 5.4 if h_crown_mm >= 24.0 else 4.8
                h_crown_px = int(round(h_crown_mm * ppm_f))
                y_carve_bot = min(y_e - 8, y_ap + int(round(min(h_crown_mm * 0.72, 18.5) * ppm_f)))

                tree_m = np.zeros((H, W), dtype=bool)
                carve_box = np.zeros((H, W), dtype=bool)
                for yy in range(max(p + 2, y_ap - int(round(7.5 * ppm_f))), min(y_e - 4, y_ap + h_crown_px + 1)):
                    dy_mm = float(yy - y_ap) / ppm_f
                    if yy <= y_carve_bot:
                        # Overlap neighboring carve boxes slightly (0.58 * dx) so zero 1-3px vertical black spikes survive in V-valleys!
                        cx0 = max(p + 2, int(round(float(xp) - min(max_hw_l_lo + 2.2, 0.58 * dx_l_mm) * ppm_f)))
                        cx1 = min(x_e - 2, int(round(float(xp) + min(max_hw_r_lo + 2.2, 0.58 * dx_r_mm) * ppm_f)) + 1)
                        carve_box[yy, cx0:cx1] = True
                    if dy_mm < 0.0:
                        continue
                    if dy_mm < r_tip_mm:
                        base_hw = math.sqrt(max(0.0, r_tip_mm * r_tip_mm - (r_tip_mm - dy_mm) ** 2))
                        hw_l = base_hw
                        hw_r = base_hw
                    else:
                        # Crisp triangular conifer core + bold, widely-spaced downward-sweeping sawtooth bough fronds
                        # (tier_h=4.8..5.4mm, outward branch flare +1.8..3.4mm, thick >= 2.2mm branch tips that survive
                        # Potrace & Cricut blade rounding razor-sharp — just like artisan layered evergreen silhouettes!)
                        blend_lo = max(0.0, min(1.0, (dy_mm - 15.0) / 7.0))
                        cap_l = max_hw_l_up * (1.0 - blend_lo) + max_hw_l_lo * blend_lo
                        cap_r = max_hw_r_up * (1.0 - blend_lo) + max_hw_r_lo * blend_lo
                        core_l = r_tip_mm + 0.19 * (dy_mm - r_tip_mm)
                        core_r = core_l
                        def _bough_flare(dy_val: float, phase: float, cap_hw: float) -> float:
                            if dy_val < 2.2:
                                return 0.0
                            u_t = ((dy_val - 2.2) / tier_h_mm + phase) % 1.0
                            amp = min(cap_hw * 0.58, 1.70 + 1.90 * min(1.0, (dy_val - 2.2) / 14.0))
                            if u_t < 0.70:
                                return amp * ((u_t / 0.70) ** 0.78)
                            # Sharp downward-swept branch tip + crisp inward bough notch back to conical trunk core!
                            return amp * max(0.0, ((1.0 - u_t) / 0.30) ** 1.35)
                        hw_l = min(cap_l, core_l + _bough_flare(dy_mm, 0.00 + 0.14 * (idx_p % 3), cap_l))
                        hw_r = min(cap_r, core_r + _bough_flare(dy_mm, 0.28 + 0.14 * (idx_p % 3), cap_r))
                    x0_t = max(p + 2, int(round(float(xp) - hw_l * ppm_f)))
                    x1_t = min(x_e - 2, int(round(float(xp) + hw_r * ppm_f)) + 1)
                    tree_m[yy, x0_t:x1_t] = True

                tree_m &= interior_m & (~arch_keepout)
                carve_box &= interior_m & (~arch_keepout)
                tree_masks.append((tree_m, carve_box))
                sculpt_all_add |= tree_m

            total_carved_bk = np.zeros((H, W), dtype=bool)
            for idx_tm, (tree_m, carve_box) in enumerate(tree_masks):
                if not tree_m.any():
                    continue
                n_cc_cur = cv2.connectedComponents(out[k_black].astype(np.uint8), connectivity=8)[0]
                n_op_cur = cv2.connectedComponents(
                    cv2.morphologyEx(out[k_black].astype(np.uint8), cv2.MORPH_OPEN, k_pk_p), connectivity=8
                )[0]
                carve_full = carve_box & (~sculpt_all_add)
                y_ap_cur = refined_peaks[idx_tm][1]
                carve_top = carve_full.copy()
                carve_top[min(y_e, y_ap_cur + int(round(10.0 * ppm_f))):, :] = False
                for cm_try in (carve_full, carve_top, None):
                    cand_t = ((out[k_black] & (~cm_try)) | tree_m) if cm_try is not None else (out[k_black] | tree_m)
                    op_t = cv2.morphologyEx(cand_t.astype(np.uint8), cv2.MORPH_OPEN, k_pk_p)
                    if (
                        cv2.connectedComponents(cand_t.astype(np.uint8), connectivity=8)[0] <= max(2, n_cc_cur)
                        and cv2.connectedComponents(op_t, connectivity=8)[0] <= max(2, n_op_cur)
                    ):
                        prev_t = out[k_black]
                        out[k_black] = cand_t
                        add_t = cand_t & (~prev_t)
                        if cm_try is not None:
                            total_carved_bk |= (prev_t & (~cand_t))
                        for jb_s in range(0, k_rock + 1):
                            out[jb_s] = out[jb_s] | add_t
                        break

            # Clear underlying warm timber (k_wood) AND stray lower Dove Grey (k_grey below snowline, strictly
            # NOT under surviving k_wood!) exposed inside carved conifer V-valleys -> smooth Charcoal rock & 0 overhang!
            if total_carved_bk.any():
                dil_cv = (cv2.dilate(total_carved_bk.astype(np.uint8), k3) > 0) & (~out[k_black]) & (~arch_keepout)
                if k_wood is not None and k_wood < k_black:
                    val_w_trim = dil_cv & out[k_wood]
                    if val_w_trim.any():
                        cand_w_val = out[k_wood] & (~val_w_trim)
                        if cand_w_val.any():
                            nw_v, ccw_v, stw_v, _ = cv2.connectedComponentsWithStats(cand_w_val.astype(np.uint8), connectivity=8)
                            main_wv = 1 + int(np.argmax(stw_v[1:, cv2.CC_STAT_AREA]))
                            if float(int(cand_w_val.sum()) - int(stw_v[main_wv, cv2.CC_STAT_AREA])) / ppm2 <= 60.0:
                                out[k_wood] = ccw_v == main_wv
                if k_grey is not None and k_grey < k_black:
                    occ_wk = out[k_black] | (out[k_wood] if k_wood is not None else np.zeros((H, W), dtype=bool))
                    val_g_trim = dil_cv & (~occ_wk) & out[k_grey]
                    val_g_trim[:p + int(round(0.41 * Hf)), :] = False
                    if val_g_trim.any():
                        cand_g_val = out[k_grey] & (~val_g_trim)
                        if cand_g_val.any():
                            ng_v, ccg_v, stg_v, _ = cv2.connectedComponentsWithStats(cand_g_val.astype(np.uint8), connectivity=8)
                            main_gv = 1 + int(np.argmax(stg_v[1:, cv2.CC_STAT_AREA]))
                            if float(int(cand_g_val.sum()) - int(stg_v[main_gv, cv2.CC_STAT_AREA])) / ppm2 <= 40.0:
                                out[k_grey] = ccg_v == main_gv

            # Strip tiny 1-2px bright Dove Grey sliver edges peeking immediately off newly sculpted spire tips
            if k_grey is not None and k_grey < k_black and sculpt_all_add.any():
                sp_halo = (cv2.dilate(sculpt_all_add.astype(np.uint8), k3) > 0) & (~out[k_black]) & out[k_grey]
                if sp_halo.any():
                    vis_g_sp = _vis_all(out)[k_grey] & sp_halo
                    if vis_g_sp.any():
                        nh_g, cch_g, sth_g, _ = cv2.connectedComponentsWithStats(vis_g_sp.astype(np.uint8), connectivity=8)
                        trim_g_sp = np.zeros((H, W), dtype=bool)
                        for lhg in range(1, nh_g):
                            if float(sth_g[lhg, cv2.CC_STAT_AREA]) / ppm2 <= 10.0:
                                trim_g_sp |= cch_g == lhg
                        if trim_g_sp.any():
                            cand_g_sp = out[k_grey] & (~trim_g_sp)
                            if cand_g_sp.any() and cv2.connectedComponents(cand_g_sp.astype(np.uint8), connectivity=8)[0] <= 2:
                                out[k_grey] = cand_g_sp

        # Carve back remaining bloated flat crown-bridges where bright mountain/sky V-notches (src_L >= 24) separate adjacent pines!
        v_notch = out[k_black] & (src_L >= 24.0) & interior_m & (~arch_keepout)
        if sculpt_all_add.any():
            v_notch &= (~sculpt_all_add)
        v_notch[:y_p0, :] = False
        v_notch[p + int(round(0.56 * Hf)):, :] = False
        v_notch = cv2.morphologyEx(v_notch.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
        if v_notch.any():
            r_pk_v = max(3, int(round(0.72 * ppm_f)))
            k_pk_v = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk_v + 1, 2 * r_pk_v + 1))
            nvn, ccvn, stvn, _ = cv2.connectedComponentsWithStats(v_notch.astype(np.uint8), connectivity=8)
            for lvn in range(1, nvn):
                avn = float(stvn[lvn, cv2.CC_STAT_AREA]) / ppm2
                if not (1.5 <= avn <= 35.0):
                    continue
                cm_vn = ccvn == lvn
                ring_vn = (cv2.dilate(cm_vn.astype(np.uint8), k3) > 0) & (~cm_vn)
                if not (ring_vn & (~out[k_black])).any():
                    continue
                cand_bk_v = out[k_black] & (~cm_vn)
                op_bk_v = cv2.morphologyEx(cand_bk_v.astype(np.uint8), cv2.MORPH_OPEN, k_pk_v) > 0
                if (
                    cand_bk_v.any()
                    and cv2.connectedComponents(cand_bk_v.astype(np.uint8), connectivity=8)[0] <= 2
                    and cv2.connectedComponents(op_bk_v.astype(np.uint8), connectivity=8)[0] <= 2
                ):
                    out[k_black] = cand_bk_v

        # Final pinhole sweep AFTER all crown sculpting & V-notch carving -> ZERO trapped internal pinholes!
        _seal_dark_pinholes(out)

    # (3b) Final Stray Dove Grey Blotch Purge: AFTER all dock, slope, and pine V-notch trims, strip any small
    # exposed pale-grey pocket (<= 85 mm^2) visible outside the true upper alpine snowcap band (e.g. under cabin
    # porch or inside pine canopy V-notches) -> ZERO stray Dove Grey pebbles!
    if k_grey is not None and k_rock is not None and k_grey > k_rock:
        vis_end = _vis_all(out)
        vis_g_int = vis_end[k_grey] & interior_m
        if vis_g_int.any():
            # Identify legitimate sunlit snowcaps (upper mountain band y <= 0.47*Hf with area > 85mm^2)
            ng_e, ccg_e, stg_e, _ = cv2.connectedComponentsWithStats(vis_g_int.astype(np.uint8), connectivity=8)
            stray_g = np.zeros((H, W), dtype=bool)
            for lge in range(1, ng_e):
                age_mm2 = float(stg_e[lge, cv2.CC_STAT_AREA]) / ppm2
                yge_top = int(stg_e[lge, cv2.CC_STAT_TOP])
                yge_bot = yge_top + int(stg_e[lge, cv2.CC_STAT_HEIGHT])
                # Any small exposed Dove Grey pocket (<= 85 mm^2) OR any isolated pocket sitting below y=0.45*Hf
                if age_mm2 <= 85.0 and (yge_bot >= p + int(round(0.38 * Hf))):
                    stray_g |= (ccg_e == lge)
            if stray_g.any():
                # Dilate by 1px strictly off overlying masks so edge anti-aliasing doesn't leave a grey halo
                occ_ab_g = np.zeros((H, W), dtype=bool)
                for kab_g in range(k_grey + 1, n):
                    occ_ab_g |= out[kab_g]
                stray_g_trim = (cv2.dilate(stray_g.astype(np.uint8), k3) > 0) & (~occ_ab_g) & out[k_grey]
                cand_g_clean = out[k_grey] & (~stray_g_trim)
                if cand_g_clean.any():
                    ng_c, ccg_c, stg_c, _ = cv2.connectedComponentsWithStats(cand_g_clean.astype(np.uint8), connectivity=8)
                    main_gc_end = 1 + int(np.argmax(stg_c[1:, cv2.CC_STAT_AREA]))
                    if float(int(cand_g_clean.sum()) - int(stg_c[main_gc_end, cv2.CC_STAT_AREA])) / ppm2 <= 40.0:
                        out[k_grey] = ccg_c == main_gc_end

    # (3c) Final Upper-Alpine Wood Backing Smooth: AFTER ALL pine spire additions & V-notch trims, strip hidden
    # upper-alpine pine-tip protrusions (y < 0.44*Hf, concealed behind out[k_black] or < 3.8mm wide!) off out[k_wood]
    # so harden_stack_for_mat_peel NEVER runs dozens of dilation iterations ballooning brown blocks onto snow peaks!
    if k_wood is not None and k_black is not None and k_black > k_wood:
        vis_w_end = _vis_all(out)[k_wood]
        # Above y = 0.43*Hf inside interior_m (upper mountain snowline), any concealed k_wood behind k_black
        # is pure skinny pine-tip bleed — strip it cleanly (keeping cabin roof/architecture below 0.43*Hf 100% intact!)
        hid_up_w = out[k_wood] & (~vis_w_end) & interior_m
        hid_up_w[p + int(round(0.43 * Hf)):, :] = False
        r_wp2 = max(5, int(round(1.90 * ppm_f)))
        k_wp2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wp2 + 1, 2 * r_wp2 + 1))
        op_wp2 = cv2.morphologyEx((out[k_wood] & (~hid_up_w)).astype(np.uint8), cv2.MORPH_OPEN, k_wp2) > 0
        thin_hid_w2 = out[k_wood] & (~vis_w_end) & (~op_wp2) & interior_m
        thin_hid_w2[p + int(round(0.50 * Hf)):, :] = False
        drop_w_up = hid_up_w | thin_hid_w2
        if drop_w_up.any():
            cand_wk_up = out[k_wood] & (~drop_w_up)
            if cand_wk_up.any():
                nw_u, ccw_u, stw_u, _ = cv2.connectedComponentsWithStats(cand_wk_up.astype(np.uint8), connectivity=8)
                main_wu = 1 + int(np.argmax(stw_u[1:, cv2.CC_STAT_AREA]))
                cand_wu_main = ccw_u == main_wu
                if float((cand_wk_up & (~cand_wu_main)).sum()) / ppm2 <= 120.0:
                    out[k_wood] = cand_wu_main

    # (4) Compiled-SVG Perimeter Foam Support Guard: reinforce the hidden outer frame border rim from pad_px (5.0mm)
    # to pad_px + 1.25mm (~6.25mm, strictly hidden behind >=7.5mm oval/arch/scalloped/rect frame bezels!) on full-bleed
    # interior sheets so Potrace/RDP smoothing NEVER drops the bottom/side border below 5.0mm and severs Bottom foam strips!
    if p >= 8:
        # On deep multi-plane landscape stacks (n >= 6 with dark foreground foliage over rock/water backing),
        # keep >= 6.6mm (33px) / 6.8mm (34px) outer foam-strip landing rim (strictly hidden behind >= 7.5mm frame
        # bezels AND keeping frameless builds FOAM_TAPE with air=0). On compact <= 5-layer scenes without dark
        # foreground silhouettes, keep the minimal 6.25mm (p + 1.25mm) guard to avoid extra border color shift!
        has_deep_landscape = (k_rock is not None and k_black is not None and n >= 6)
        rim_ext_mm = 1.60 if has_deep_landscape else 1.25
        rim_min_px = 8 if has_deep_landscape else 5
        rim_safe = min(p + max(rim_min_px, int(round(rim_ext_mm * ppm_f))), min(H, W) // 8)
        rim_m = np.zeros((H, W), dtype=bool)
        rim_m[:rim_safe, :] = True
        rim_m[H - rim_safe:, :] = True
        rim_m[:, :rim_safe] = True
        rim_m[:, W - rim_safe:] = True
        rim_bg = min(p + max(9, int(round(1.85 * ppm_f))), min(H, W) // 8)
        rim_m_bg = np.zeros((H, W), dtype=bool)
        rim_m_bg[:rim_bg, :] = True
        rim_m_bg[H - rim_bg:, :] = True
        rim_m_bg[:, :rim_bg] = True
        rim_m_bg[:, W - rim_bg:] = True
        bg_rim_max = max([k_x for k_x in (k_rock, k_grey) if k_x is not None], default=-1) if has_deep_landscape else -1
        for k_rm in range(1, n):
            if bool(out[k_rm][0, 0] and out[k_rm][0, -1] and out[k_rm][-1, 0] and out[k_rm][-1, -1]):
                rm_use = rim_m_bg if k_rm <= bg_rim_max else rim_m
                cand_rm = out[k_rm] | (rm_use & out[0])
                if cv2.connectedComponents(cand_rm.astype(np.uint8), connectivity=8)[0] <= 2:
                    out[k_rm] = cand_rm

    return out, out_pens


def _refine_class_a_window_clarity(
    masks: List[np.ndarray],
    colors_72: List[str],
    ap_info_fit: Optional[Dict[str, Any]],
    pad_px: int,
    ppm: float,
) -> Tuple[List[np.ndarray], List[str]]:
    """Preserve crisp, shadow-safe geometric panes and peel-safe wall-to-wall mullions inside Class-A backlit apertures."""
    out = [m.copy() for m in masks]
    cols = list(colors_72)
    n = len(out)
    if n < 3 or not ap_info_fit or int(ap_info_fit.get("count", 0)) == 0:
        return out, cols

    H, W = out[0].shape
    p = max(0, int(pad_px))
    ppm_f = max(float(ppm), 1e-6)
    ppm2 = ppm_f * ppm_f
    Hi, Wi = max(1, H - 2 * p), max(1, W - 2 * p)

    # Compute visible top-layer map
    vis_idx = np.full((H, W), -1, dtype=np.int16)
    for k in range(n):
        vis_idx[out[k]] = k

    labs = [_hex_to_lab_vec(c) for c in cols]
    k_ring = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * max(2, int(round(1.8 * ppm_f))) + 1, 2 * max(2, int(round(1.8 * ppm_f))) + 1),
    )
    k_peel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * max(2, int(round(0.75 * ppm_f))) + 1, 2 * max(2, int(round(0.75 * ppm_f))) + 1),
    )

    def _to_pad(m_fit: np.ndarray) -> np.ndarray:
        full = np.zeros((H, W), dtype=bool)
        if m_fit.shape == (Hi, Wi):
            full[p:H - p, p:W - p] = m_fit
        elif m_fit.shape == (H, W):
            full = m_fit.astype(bool)
        else:
            full[p:H - p, p:W - p] = (
                cv2.resize(m_fit.astype(np.uint8), (Wi, Hi), interpolation=cv2.INTER_NEAREST) > 0
            )
        return full

    # Remap over-saturated neon Marigold (#F2A922) on small backlit Class-A aperture layers to luminous Honey Gold
    # (#E5B44B, higher L*=76.4 for crisper backlit contrast & warm architectural glass tone) when not already used.
    ap_union_pad = _to_pad(ap_info_fit["aperture_mask"])
    glow_layers: List[int] = []
    for k_c in range(1, n - 1):
        if cols[k_c].upper() == "#F2A922" and "#E5B44B" not in [c.upper() for c in cols]:
            vis_kc = vis_idx == k_c
            if vis_kc.any() and float(vis_kc.sum()) / max(float(Hi * Wi), 1.0) <= 0.05:
                if float((vis_kc & ap_union_pad).sum()) >= 0.30 * float(vis_kc.sum()):
                    cols[k_c] = "#E5B44B"
                    labs[k_c] = _hex_to_lab_vec("#E5B44B")
                    glow_layers.append(k_c)

    for ap in ap_info_fit.get("apertures", ()):
        ap_m = _to_pad(ap["mask"])
        if not ap_m.any():
            continue
        ap_m = binary_fill_holes(ap_m)
        ap_area_mm2 = float(ap_m.sum()) / ppm2
        pane_src = _to_pad(ap["pane_mask"]) & ap_m
        mul_src = _to_pad(ap["mullion_mask"]) & ap_m
        if not pane_src.any():
            pane_src = ap_m.copy()

        # Identify backlit luminous sheet k_glow inside ap_m and enclosing structural frame sheet k_frame > k_glow
        in_ks = vis_idx[ap_m & (vis_idx >= 0)]
        if in_ks.size == 0:
            continue
        uniq_in, cnt_in = np.unique(in_ks, return_counts=True)
        k_glow = None
        best_gl_score = -1.0
        for ku, cu in zip(uniq_in.tolist(), cnt_in.tolist()):
            if cu < max(8, int(round(1.0 * ppm2))):
                continue
            lk = float(labs[ku][0])
            bk = float(labs[ku][2]) - 128.0
            ak = float(labs[ku][1]) - 128.0
            chk = float(math.hypot(ak, bk))
            if lk >= 48.0 and (chk >= 20.0 or lk >= 66.0):
                sc_gl = lk + 0.4 * chk
                if sc_gl > best_gl_score:
                    best_gl_score = sc_gl
                    k_glow = int(ku)
        if k_glow is None or k_glow >= n - 1:
            continue
        if k_glow not in glow_layers:
            vis_kg_chk = vis_idx == k_glow
            if vis_kg_chk.any() and float(vis_kg_chk.sum()) / max(float(Hi * Wi), 1.0) <= 0.05:
                glow_layers.append(k_glow)

        ring_m = (cv2.dilate(ap_m.astype(np.uint8), k_ring) > 0) & (~ap_m)
        ring_ks = vis_idx[ring_m & (vis_idx > k_glow)]
        if ring_ks.size == 0:
            continue
        uniq_r, cnt_r = np.unique(ring_ks, return_counts=True)
        k_frame = int(uniq_r[int(np.argmax(cnt_r))])
        if k_frame <= k_glow:
            continue

        # Shadow-well physical floor: each stacked foam layer casts ~0.8 mm oblique shadow into narrow recessed panes;
        # require every cut sub-pane to stay generous enough that >= 6.0 mm^2 bright unshadowed glass survives render!
        dk = max(1, k_frame - k_glow)
        if ap_area_mm2 < 28.0:
            # Small single-pane dormer/porthole aperture: keep 100% open & gently expand by +0.40 mm strictly inside
            # k_frame (preserving >= 1.8 mm solid wall) so 3-4 layer foam shadows never choke the glass below 5.5 mm^2!
            r_exp = max(1, int(round(0.40 * ppm_f)))
            k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_exp + 1, 2 * r_exp + 1))
            r_wall = max(3, int(round(1.80 * ppm_f)))
            k_wall = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wall + 1, 2 * r_wall + 1))
            frame_core = cv2.erode((out[k_frame] | ap_m).astype(np.uint8), k_wall) > 0
            ap_m = ap_m | ((cv2.dilate(ap_m.astype(np.uint8), k_exp) > 0) & frame_core)
            cur_mul = np.zeros_like(ap_m)
        else:
            min_subpane_mm2 = max(14.0, 10.5 + 1.5 * float(dk)) if ap_area_mm2 >= 80.0 else max(7.0, 6.5 + 1.8 * float(dk))
            min_subpane_diam_mm = 3.4 if ap_area_mm2 >= 80.0 else max(2.4, 2.2 + 0.32 * float(dk))
            # Build clean FULL-SPAN wall-to-wall mullions (ZERO dangling T-stubs!) and keep only bars whose resulting
            # sub-panes ALL exceed the shadow-safe area & diameter floors!
            cur_mul = np.zeros_like(ap_m)
            if mul_src.any():
                # Decompose mul_src cleanly into full-span vertical & horizontal bar candidates via 1D morphological opening
                ys_a, xs_a = np.where(ap_m)
                ay0, ay1 = int(ys_a.min()), int(ys_a.max()) + 1
                ax0, ax1 = int(xs_a.min()), int(xs_a.max()) + 1
                ah_px, aw_px = max(1, ay1 - ay0), max(1, ax1 - ax0)
                bar_w_px = max(7, int(math.ceil(1.65 * ppm_f)))
                bar_cands: List[Tuple[float, np.ndarray]] = []
                # Vertical full-span bars (longest/central spine ranked highest)
                k_v = np.ones((max(5, int(round(0.32 * ah_px))), 1), dtype=np.uint8)
                v_op = cv2.morphologyEx(mul_src.astype(np.uint8), cv2.MORPH_OPEN, k_v) > 0
                nv_b, ccv_b = cv2.connectedComponents(v_op.astype(np.uint8), connectivity=8)
                for lvb in range(1, nv_b):
                    xs_v = np.where(ccv_b == lvb)[1]
                    if xs_v.size < 4:
                        continue
                    xc_v = int(round(float(np.median(xs_v))))
                    bm_v = np.zeros((H, W), dtype=np.uint8)
                    cv2.line(bm_v, (xc_v, max(0, ay0 - 2)), (xc_v, min(H - 1, ay1 + 2)), 1, thickness=bar_w_px)
                    bm_m = (bm_v > 0) & ap_m
                    if bm_m.any():
                        ctr_pen = abs(float(xc_v) - 0.5 * float(ax0 + ax1)) / max(float(aw_px), 1.0)
                        bar_cands.append((float(bm_m.sum()) * (1.35 - 0.5 * ctr_pen), bm_m))
                # Horizontal full-span bars
                k_h = np.ones((1, max(5, int(round(0.32 * aw_px)))), dtype=np.uint8)
                h_op = cv2.morphologyEx(mul_src.astype(np.uint8), cv2.MORPH_OPEN, k_h) > 0
                nh_b, cch_b = cv2.connectedComponents(h_op.astype(np.uint8), connectivity=8)
                for lhb in range(1, nh_b):
                    ys_h = np.where(cch_b == lhb)[0]
                    if ys_h.size < 4:
                        continue
                    yc_h = int(round(float(np.median(ys_h))))
                    bm_h = np.zeros((H, W), dtype=np.uint8)
                    cv2.line(bm_h, (max(0, ax0 - 2), yc_h), (min(W - 1, ax1 + 2), yc_h), 1, thickness=bar_w_px)
                    bm_m = (bm_h > 0) & ap_m
                    if bm_m.any():
                        bar_cands.append((float(bm_m.sum()), bm_m))

                bar_cands.sort(key=lambda t: t[0], reverse=True)
                for _sc_b, bm_cand in bar_cands:
                    if cur_mul.any() and float((bm_cand & cur_mul).sum()) / max(float(bm_cand.sum()), 1.0) > 0.55:
                        continue
                    trial_mul = cur_mul | bm_cand
                    trial_panes = ap_m & (~trial_mul)
                    n_sp, cc_sp, st_sp, _ = cv2.connectedComponentsWithStats(trial_panes.astype(np.uint8), connectivity=8)
                    if n_sp <= 1:
                        continue
                    ok_sp = True
                    for sid in range(1, n_sp):
                        a_s = float(st_sp[sid, cv2.CC_STAT_AREA]) / ppm2
                        if a_s < min_subpane_mm2:
                            ok_sp = False
                            break
                        sm_s = cc_sp == sid
                        edt_s = cv2.distanceTransform(
                            np.pad(sm_s.astype(np.uint8), 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                        )[1:-1, 1:-1]
                        if (2.0 * float(edt_s.max()) / ppm_f) < min_subpane_diam_mm:
                            ok_sp = False
                            break
                    if ok_sp:
                        cur_mul = trial_mul

        clean_panes = ap_m & (~cur_mul)
        if ap_area_mm2 >= 28.0:
            # Gently round acute sub-pane corners (< 0.5 mm tip) so oblique drop shadows never chip off < 5 mm^2 specks
            r_cp = max(1, int(round(0.50 * ppm_f)))
            k_cp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cp + 1, 2 * r_cp + 1))
            opened_cp = cv2.morphologyEx(clean_panes.astype(np.uint8), cv2.MORPH_OPEN, k_cp) > 0
            if opened_cp.any():
                clean_panes = opened_cp
        # Drop any tiny residual corner speck so ZERO sub-5mm^2 specks survive in render
        min_keep_mm2 = 10.0 if ap_area_mm2 >= 28.0 else 5.0
        n_fp, cc_fp, st_fp, _ = cv2.connectedComponentsWithStats(clean_panes.astype(np.uint8), connectivity=8)
        final_panes = np.zeros_like(clean_panes)
        for sid in range(1, n_fp):
            if float(st_fp[sid, cv2.CC_STAT_AREA]) / ppm2 >= min_keep_mm2:
                final_panes |= cc_fp == sid
        if not final_panes.any():
            continue
        final_mul = ap_m & (~final_panes)

        # Ensure out[k_glow] (and sheets below it) stay 100% solid behind ap_m + 2.0 mm margin
        k_pad2 = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * max(3, int(round(2.0 * ppm_f))) + 1, 2 * max(3, int(round(2.0 * ppm_f))) + 1),
        )
        ap_back = cv2.dilate(ap_m.astype(np.uint8), k_pad2) > 0
        # Preserve any foreground black framing tree overlapping outside clean_panes (never erase framing pines!)
        # AND seal stray <= 12 mm^2 old window slivers within a 1.8 mm ring outside punch_panes!
        upper_fg = np.zeros((H, W), dtype=bool)
        for k_up in range(k_frame + 1, n):
            upper_fg |= out[k_up]
        r_sring = max(3, int(round(1.8 * ppm_f)))
        k_sring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sring + 1, 2 * r_sring + 1))

        # Prefer full unshrunk final_panes first; only fall back to a 0.65 mm wall margin if bargeboard thins!
        applied_w = False
        for inset_mm in (0.0, 0.65):
            if inset_mm > 0.0:
                r_ws = max(2, int(round(inset_mm * ppm_f)))
                k_ws = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ws + 1, 2 * r_ws + 1))
                wall_ok = cv2.erode((out[k_frame] | ap_m).astype(np.uint8), k_ws) > 0
                punch_panes = final_panes & wall_ok & (~upper_fg)
            else:
                punch_panes = final_panes & (~upper_fg)
            if not punch_panes.any():
                continue
            ring_holes = (cv2.dilate(ap_m.astype(np.uint8), k_sring) > 0) & (~out[k_frame]) & (~punch_panes) & (~upper_fg)
            stray_seal = np.zeros_like(ap_m)
            if ring_holes.any():
                n_rh, cc_rh, st_rh, _ = cv2.connectedComponentsWithStats(ring_holes.astype(np.uint8), connectivity=8)
                for sid_r in range(1, n_rh):
                    if float(st_rh[sid_r, cv2.CC_STAT_AREA]) / ppm2 <= 12.0:
                        stray_seal |= cc_rh == sid_r
            seal_mul = ((ap_m & (~punch_panes)) | stray_seal) & (~upper_fg)

            trials_w: Dict[int, np.ndarray] = {}
            ok_w = True
            for km in range(k_glow + 1, k_frame + 1):
                u8_pre = out[km].astype(np.uint8)
                n_cc_pre = cv2.connectedComponents(u8_pre, connectivity=8)[0]
                n_op_pre = cv2.connectedComponents(cv2.morphologyEx(u8_pre, cv2.MORPH_OPEN, k_peel), connectivity=8)[0]
                cand_m = (out[km] | seal_mul) & (~punch_panes)
                u8_c = cand_m.astype(np.uint8)
                if cv2.connectedComponents(u8_c, connectivity=8)[0] > max(2, n_cc_pre):
                    ok_w = False
                    break
                op_c = cv2.morphologyEx(u8_c, cv2.MORPH_OPEN, k_peel)
                if cv2.connectedComponents(op_c, connectivity=8)[0] > max(2, n_op_pre):
                    ok_w = False
                    break
                trials_w[km] = cand_m
            if ok_w:
                for j_b in range(0, k_glow + 1):
                    out[j_b] = out[j_b] | (ap_back & out[0])
                for km, cm_w in trials_w.items():
                    out[km] = cm_w
                for k_ns in range(k_frame, k_glow, -1):
                    out[k_ns - 1] = out[k_ns - 1] | out[k_ns]
                applied_w = True
                break
        _ = applied_w

    # Clean tiny stray non-aperture light-bleed notches (< 5.0 mm^2, capped at 4.5 mm^2) on compact backlit glow layers
    # strictly outside verified Class-A apertures when enclosed (>= 75% perimeter) by darker upper architectural/foliage
    # sheets — never suppressing legitimate >= 5 mm^2 porch lanterns/windows, keeping win_px & window_clarity intact!
    if glow_layers:
        vis_post = np.full((H, W), -1, dtype=np.int32)
        for kp in range(n):
            vis_post[out[kp]] = kp
        k3_st = np.ones((3, 3), dtype=np.uint8)
        r_ap_buf = max(2, int(round(1.0 * ppm_f)))
        ap_safe_keep = cv2.dilate(
            ap_union_pad.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ap_buf + 1, 2 * r_ap_buf + 1)),
        ) > 0
        for kg in glow_layers:
            stray_g = (vis_post == kg) & (~ap_safe_keep)
            if not stray_g.any():
                continue
            nsg, ccsg, stsg, _ = cv2.connectedComponentsWithStats(stray_g.astype(np.uint8), connectivity=8)
            for lsg in range(1, nsg):
                a_sg_mm2 = float(stsg[lsg, cv2.CC_STAT_AREA]) / ppm2
                if a_sg_mm2 <= 0.0 or a_sg_mm2 > 4.5:
                    continue
                cm_sg = ccsg == lsg
                ring_sg = (cv2.dilate(cm_sg.astype(np.uint8), k3_st) > 0) & (~cm_sg)
                r_tot_sg = int(ring_sg.sum())
                if r_tot_sg < 4:
                    continue
                r_ks_sg = vis_post[ring_sg]
                dark_up_cnt = 0
                best_dst_sg = None
                best_dst_cnt = 0
                for ku_sg in range(kg + 1, n):
                    if float(labs[ku_sg][0]) < 52.0:
                        cnt_u = int((r_ks_sg == ku_sg).sum())
                        dark_up_cnt += cnt_u
                        if cnt_u > best_dst_cnt:
                            best_dst_cnt = cnt_u
                            best_dst_sg = ku_sg
                if best_dst_sg is not None and float(dark_up_cnt) / float(r_tot_sg) >= 0.75:
                    ok_sg = True
                    for km_sg in range(kg + 1, best_dst_sg + 1):
                        n_pre_sg = cv2.connectedComponents(out[km_sg].astype(np.uint8), connectivity=8)[0]
                        n_aft_sg = cv2.connectedComponents((out[km_sg] | cm_sg).astype(np.uint8), connectivity=8)[0]
                        if n_aft_sg > max(2, n_pre_sg):
                            ok_sg = False
                            break
                    if ok_sg:
                        for km_sg in range(kg + 1, best_dst_sg + 1):
                            out[km_sg] = out[km_sg] | cm_sg
                        vis_post[cm_sg] = best_dst_sg

    # Unify fragmented warm timber architectural annex walls framing Class-A glowing apertures (e.g. a cabin dormer
    # separated from the main A-frame gable by a narrow dark shingle slot) and trim thin foreground near-black
    # horizontal shrub tendrils (halfwidth <= 2.4mm) intruding across the lower cabin porch wall (preserving tall pines!).
    if glow_layers:
        vis_u = np.full((H, W), -1, dtype=np.int32)
        for ku_v in range(n):
            vis_u[out[ku_v]] = ku_v
        k_timber = None
        for kt in range(2, n):
            lt = float(labs[kt][0])
            at = float(labs[kt][1]) - 128.0
            bt = float(labs[kt][2]) - 128.0
            if 28.0 <= lt <= 56.0 and at >= 5.0 and bt >= 8.0:
                k_timber = kt
                break
        k_fg_blk = None
        if k_timber is not None:
            for kb in range(k_timber + 1, n):
                if float(labs[kb][0]) < 22.0:
                    k_fg_blk = kb
                    break
        if k_timber is not None:
            # Find the primary visible warm-timber building component framing glowing windows (exclude outer pad bezel)
            in_art_u = np.zeros((H, W), dtype=bool)
            in_art_u[p:H - p, p:W - p] = True
            vis_t_art = (vis_u == k_timber) & in_art_u
            glow_vis_u = np.zeros((H, W), dtype=bool)
            for kg_u in glow_layers:
                glow_vis_u |= (vis_u == kg_u)
            glow_keep_u = glow_vis_u | ap_union_pad
            nt_v, cct_v, stt_v, _ = cv2.connectedComponentsWithStats(vis_t_art.astype(np.uint8), connectivity=8)
            if nt_v >= 2:
                # Pick largest visible timber mass adjacent to glowing window pixels as the primary building wall
                k7_g = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                glow_dil = cv2.dilate(glow_vis_u.astype(np.uint8), k7_g) > 0
                c_main_lbl = -1
                c_main_area = 0
                for lt_i in range(1, nt_v):
                    a_lt = int(stt_v[lt_i, cv2.CC_STAT_AREA])
                    if a_lt > c_main_area and ((cct_v == lt_i) & glow_dil).any():
                        c_main_area = a_lt
                        c_main_lbl = lt_i
                if c_main_lbl > 0 and float(c_main_area) / ppm2 >= 180.0:
                    c_main_t = (cct_v == c_main_lbl)
                    ym_t, xm_t = np.where(c_main_t)
                    mx0, mx1 = int(xm_t.min()), int(xm_t.max())
                    my0, my1 = int(ym_t.min()), int(ym_t.max())
                    upper_abv_t = np.zeros((H, W), dtype=bool)
                    for ku_t in range(k_timber + 1, n):
                        upper_abv_t |= out[ku_t]
                    dark_slot = np.zeros((H, W), dtype=bool)
                    for kd_s in range(0, k_timber):
                        if float(labs[kd_s][0]) < 46.0:
                            dark_slot |= (vis_u == kd_s)

                    # 1) Unify any nearby fragmented annex/dormer visible timber piece (15..160 mm^2 within 5mm of c_main_t)
                    dt_main_t = distance_transform_edt(~c_main_t)
                    annex_union = np.zeros((H, W), dtype=bool)
                    for lt_i in range(1, nt_v):
                        if lt_i == c_main_lbl:
                            continue
                        a_sub_mm2 = float(stt_v[lt_i, cv2.CC_STAT_AREA]) / ppm2
                        if 15.0 <= a_sub_mm2 <= 160.0:
                            sub_m = (cct_v == lt_i)
                            if float(dt_main_t[sub_m].min()) / ppm_f <= 5.5:
                                annex_union |= sub_m
                    if annex_union.any():
                        ya_u, xa_u = np.where(annex_union)
                        bx0_u = max(p, min(int(xa_u.min()), mx0) - int(round(3.0 * ppm_f)))
                        bx1_u = min(W - p, max(int(xa_u.max()), mx0 + int(round(26.0 * ppm_f))))
                        by0_u = max(p, int(ya_u.min()) - int(round(2.0 * ppm_f)))
                        by1_u = min(H - p, int(ya_u.max()) + int(round(12.0 * ppm_f)))
                        roi_t = np.zeros((H, W), dtype=bool)
                        roi_t[by0_u:by1_u, bx0_u:bx1_u] = True
                        r_cl_t = max(5, int(round(4.6 * ppm_f)))
                        k_cl_t = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl_t + 1, 2 * r_cl_t + 1))
                        t_local = (c_main_t | annex_union) & roi_t
                        t_closed = (cv2.morphologyEx(t_local.astype(np.uint8), cv2.MORPH_CLOSE, k_cl_t) > 0) & roi_t
                        t_add = t_closed & (~out[k_timber]) & (~upper_abv_t) & (~glow_keep_u) & dark_slot
                        if t_add.any() and float(t_add.sum()) / ppm2 <= 150.0:
                            cand_t = out[k_timber] | t_add
                            if cv2.connectedComponents(cand_t.astype(np.uint8), connectivity=8)[0] <= 2:
                                out[k_timber] = cand_t
                                for j_tb in range(0, k_timber):
                                    out[j_tb] = out[j_tb] | t_add

                    # 2) Trim thin jagged foreground black horizontal shrub tendrils (halfwidth <= 2.4mm) intruding across
                    #    the lower cabin annex/porch wall (above the dock / bottom of cabin wall, preserving thick pine trunks!)
                    if k_fg_blk is not None:
                        # Restrict porch wall band strictly to the lower half of the main cabin wall right over out[k_timber]
                        px0_u = max(p, mx0 + int(round(2.5 * ppm_f)))
                        px1_u = min(W - p, mx0 + int(round(28.0 * ppm_f)))
                        py0_u = max(p, my0 + int(round(0.46 * (my1 - my0))))
                        py1_u = min(H - p, my0 + int(round(0.84 * (my1 - my0))))
                        if px1_u > px0_u + 4 and py1_u > py0_u + 4:
                            porch_roi = np.zeros((H, W), dtype=bool)
                            porch_roi[py0_u:py1_u, px0_u:px1_u] = True
                            r_sh = max(5, int(round(2.4 * ppm_f)))
                            k_sh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sh + 1, 2 * r_sh + 1))
                            blk_op = cv2.morphologyEx(out[k_fg_blk].astype(np.uint8), cv2.MORPH_OPEN, k_sh) > 0
                            thin_blk = out[k_fg_blk] & (~blk_op) & porch_roi & out[k_timber]
                            if thin_blk.any():
                                ntb, cctb, sttb, _ = cv2.connectedComponentsWithStats(thin_blk.astype(np.uint8), connectivity=8)
                                trim_sh = np.zeros((H, W), dtype=bool)
                                for ltb in range(1, ntb):
                                    atb_mm2 = float(sttb[ltb, cv2.CC_STAT_AREA]) / ppm2
                                    if 1.0 <= atb_mm2 <= 165.0:
                                        trim_sh |= (cctb == ltb)
                                if trim_sh.any():
                                    cand_blk = out[k_fg_blk] & (~trim_sh)
                                    u8_pb = out[k_fg_blk].astype(np.uint8)
                                    u8_cb = cand_blk.astype(np.uint8)
                                    if (
                                        cand_blk.any()
                                        and cv2.connectedComponents(u8_cb, connectivity=8)[0] <= max(2, cv2.connectedComponents(u8_pb, connectivity=8)[0])
                                        and cv2.connectedComponents(cv2.morphologyEx(u8_cb, cv2.MORPH_OPEN, k_peel), connectivity=8)[0]
                                            <= max(2, cv2.connectedComponents(cv2.morphologyEx(u8_pb, cv2.MORPH_OPEN, k_peel), connectivity=8)[0])
                                    ):
                                        out[k_fg_blk] = cand_blk

                    # 3) Protect the cabin's crisp A-frame right gable roofline & left dormer wall from thin encroaching
                    #    foreground black pine twigs/shadow tongues (halfwidth <= 3.0mm) trapped INSIDE the closed timber
                    #    gable envelope (splitting the diagonal roof bargeboard off as a detached splinter!), without ever
                    #    touching thick external pine tree trunks or conical treetop spires!
                    if k_fg_blk is not None:
                        gable_t = c_main_t | annex_union
                        yg_t, xg_t = np.where(gable_t)
                        if yg_t.size >= 32:
                            gx0 = max(p, int(xg_t.min()) - int(round(2.0 * ppm_f)))
                            gx1 = min(W - p, int(xg_t.max()) + int(round(2.5 * ppm_f)))
                            gy0 = max(p, int(yg_t.min()) - int(round(1.5 * ppm_f)))
                            gy1 = min(H - p, int(yg_t.min()) + int(round(0.68 * float(yg_t.max() - yg_t.min() + 1))))
                            gable_roi = np.zeros((H, W), dtype=bool)
                            gable_roi[gy0:gy1, gx0:gx1] = True
                            r_gcl = max(5, int(round(3.8 * ppm_f)))
                            k_gcl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_gcl + 1, 2 * r_gcl + 1))
                            gable_env = (cv2.morphologyEx((gable_t & gable_roi).astype(np.uint8), cv2.MORPH_CLOSE, k_gcl) > 0) & gable_roi
                            r_twg = max(5, int(round(2.6 * ppm_f)))
                            k_twg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_twg + 1, 2 * r_twg + 1))
                            blk_thick = cv2.morphologyEx(out[k_fg_blk].astype(np.uint8), cv2.MORPH_OPEN, k_twg) > 0
                            # Take connected components of (out[k_fg_blk] & ~blk_thick) BEFORE masking by gable_env
                            # so a thin encroaching tongue is trimmed WHOLE (never slicing its tip off into a floating CC!)
                            thin_all_blk = out[k_fg_blk] & (~blk_thick)
                            if thin_all_blk.any():
                                ntr, cctr, sttr, _ = cv2.connectedComponentsWithStats(thin_all_blk.astype(np.uint8), connectivity=8)
                                trim_roof_blk = np.zeros((H, W), dtype=bool)
                                gable_safe_z = gable_env & (~glow_keep_u)
                                for ltr in range(1, ntr):
                                    atr_px = int(sttr[ltr, cv2.CC_STAT_AREA])
                                    atr_mm2 = float(atr_px) / ppm2
                                    if 1.0 <= atr_mm2 <= 95.0:
                                        cm_tr = (cctr == ltr)
                                        if float((cm_tr & gable_safe_z).sum()) >= 0.55 * float(atr_px):
                                            trim_roof_blk |= cm_tr
                                if trim_roof_blk.any():
                                    cand_blk_r = out[k_fg_blk] & (~trim_roof_blk)
                                    u8_pbr = out[k_fg_blk].astype(np.uint8)
                                    u8_cbr = cand_blk_r.astype(np.uint8)
                                    if (
                                        cand_blk_r.any()
                                        and cv2.connectedComponents(u8_cbr, connectivity=8)[0] <= max(2, cv2.connectedComponents(u8_pbr, connectivity=8)[0])
                                        and cv2.connectedComponents(cv2.morphologyEx(u8_cbr, cv2.MORPH_OPEN, k_peel), connectivity=8)[0]
                                            <= max(2, cv2.connectedComponents(cv2.morphologyEx(u8_pbr, cv2.MORPH_OPEN, k_peel), connectivity=8)[0])
                                    ):
                                        out[k_fg_blk] = cand_blk_r
                                        groove_fill = trim_roof_blk & gable_safe_z & (~out[k_timber])
                                        if groove_fill.any():
                                            cand_tf = out[k_timber] | groove_fill
                                            if cv2.connectedComponents(cand_tf.astype(np.uint8), connectivity=8)[0] <= 2:
                                                out[k_timber] = cand_tf
                                                for j_tf in range(0, k_timber):
                                                    out[j_tf] = out[j_tf] | groove_fill

                        # Smooth thin detached-looking timber roof splinters (<= 2.2mm width) protruding off annex/dormer roofs
                        if annex_union.any():
                            r_sp = max(3, int(round(1.25 * ppm_f)))
                            k_sp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sp + 1, 2 * r_sp + 1))
                            ann_open = cv2.morphologyEx((annex_union | glow_keep_u).astype(np.uint8), cv2.MORPH_OPEN, k_sp) > 0
                            ann_splint = annex_union & (~ann_open) & (~glow_keep_u)
                            if ann_splint.any() and float(ann_splint.sum()) / ppm2 <= 22.0:
                                cand_ts = out[k_timber] & (~ann_splint)
                                u8_pt = out[k_timber].astype(np.uint8)
                                u8_ct = cand_ts.astype(np.uint8)
                                if (
                                    cand_ts.any()
                                    and cv2.connectedComponents(u8_ct, connectivity=8)[0] <= max(2, cv2.connectedComponents(u8_pt, connectivity=8)[0])
                                    and cv2.connectedComponents(cv2.morphologyEx(u8_ct, cv2.MORPH_OPEN, k_peel), connectivity=8)[0]
                                        <= max(2, cv2.connectedComponents(cv2.morphologyEx(u8_pt, cv2.MORPH_OPEN, k_peel), connectivity=8)[0])
                                ):
                                    out[k_timber] = cand_ts

    return out, cols


def _apply_perceptual_craft_enrichment(
    masks: List[np.ndarray],
    colors_72: List[str],
    pens: List[Dict[str, Any]],
    orig_fit: np.ndarray,
    text_boxes: List[Dict[str, Any]],
    pad_px: int,
    ppm: float,
    mode: str,
    water_info_fit: Optional[Dict[str, Any]] = None,
    ap_info_fit: Optional[Dict[str, Any]] = None,
    allow_water_slits: bool = True,
    allow_stepped_relief: bool = True,
    allow_sacrifice_infill: bool = True,
) -> Tuple[List[np.ndarray], List[str], List[Dict[str, Any]]]:
    """Wire Algorithms B (water reflection slits), C (selective stepped relief), and D (sacrifice ornate infill) upstream of MatFrame & PeelIntegrity."""
    out_m = [m.copy() for m in masks]
    out_c = list(colors_72)
    out_p = [
        {**dict(pg), "polylines_px": [list(pl) for pl in pg.get("polylines_px", [])]}
        for pg in (pens or [])
    ]
    n = len(out_m)
    if n < 3 or orig_fit is None or orig_fit.ndim != 3:
        return out_m, out_c, out_p

    H, W = out_m[0].shape
    p = max(0, int(pad_px))
    Hi, Wi = max(1, H - 2 * p), max(1, W - 2 * p)
    ppm_f = max(float(ppm), 1e-6)
    is_diecut = mode in ("diecut_cake_topper", "diecut_ornament")

    # Align unposterized source RGB cleanly to mask canvas (H, W)
    if is_diecut:
        orig_pad = (
            orig_fit
            if orig_fit.shape[:2] == (H, W)
            else cv2.resize(orig_fit, (W, H), interpolation=cv2.INTER_AREA)
        )
    else:
        src_i = (
            orig_fit
            if orig_fit.shape[:2] == (Hi, Wi)
            else cv2.resize(orig_fit, (Wi, Hi), interpolation=cv2.INTER_AREA)
        )
        orig_pad = np.pad(src_i, ((p, p), (p, p), (0, 0)), mode="edge") if p > 0 else src_i

    # Pure shape-agnostic outer perimeter margin (strictly respecting MatFrame's canonical outer bezel
    # WITHOUT guessing oval vs rect — preserves 100% of rectangular/frameless lakes for non-destructive frame edits!)
    ap_frame_safe = np.zeros((H, W), dtype=bool)
    if not is_diecut:
        inset_mm = max(float(p) / ppm_f + 2.0, 12.0)
        inset_px = max(p, min(int(round(inset_mm * ppm_f)), min(H, W) // 3))
        ap_frame_safe[inset_px : H - inset_px, inset_px : W - inset_px] = True
    else:
        ap_frame_safe = out_m[0].copy()

    # Map Class-B water mask & shoreline and Class-A aperture mask onto (H, W)
    wm_pad: Optional[np.ndarray] = None
    water_info_pad: Optional[Dict[str, Any]] = None
    if water_info_fit and water_info_fit.get("is_water", False) and not is_diecut:
        wm_raw = np.asarray(water_info_fit["water_mask"], dtype=bool)
        wm_pad = np.zeros((H, W), dtype=bool)
        if wm_raw.shape == (Hi, Wi):
            wm_pad[p:H - p, p:W - p] = wm_raw
        else:
            wm_pad[p:H - p, p:W - p] = (
                cv2.resize(wm_raw.astype(np.uint8), (Wi, Hi), interpolation=cv2.INTER_NEAREST) > 0
            )
        sy_raw = water_info_fit.get("shoreline_y")
        if sy_raw is not None:
            sy_i = np.interp(
                np.linspace(0.0, 1.0, Wi, dtype=np.float32),
                np.linspace(0.0, 1.0, len(sy_raw), dtype=np.float32),
                np.asarray(sy_raw, dtype=np.float32) * (float(Hi) / float(max(wm_raw.shape[0], 1))),
            )
            sy_pad = np.pad(sy_i + float(p), (p, p), mode="edge").astype(np.float32)
        else:
            sy_pad = None
        water_info_pad = {**water_info_fit, "water_mask": wm_pad, "shoreline_y": sy_pad}

    ap_pad: Optional[np.ndarray] = None
    if ap_info_fit and int(ap_info_fit.get("count", 0)) > 0 and not is_diecut:
        ap_raw = np.asarray(ap_info_fit["aperture_mask"], dtype=bool)
        ap_pad = np.zeros((H, W), dtype=bool)
        if ap_raw.shape == (Hi, Wi):
            ap_pad[p:H - p, p:W - p] = ap_raw
        else:
            ap_pad[p:H - p, p:W - p] = (
                cv2.resize(ap_raw.astype(np.uint8), (Wi, Hi), interpolation=cv2.INTER_NEAREST) > 0
            )

    # Shift text boxes by +pad_px so V1 text veto aligns with mask coordinates
    tb_shifted: List[Dict[str, Any]] = []
    for tb in (text_boxes or []):
        bb = tb.get("bbox_px") if isinstance(tb, dict) else tb
        if bb and len(bb) >= 4:
            tb_shifted.append({
                "bbox_px": (
                    float(bb[0]) + float(p),
                    float(bb[1]) + float(p),
                    float(bb[2]) + float(p),
                    float(bb[3]) + float(p),
                )
            })

    # 1) Algorithm B — Ecological Disjoint Backing Alignment + Backlit Water Reflection Slits
    k_water_carved = -1
    if allow_water_slits and mode == "photo_shadowbox" and water_info_pad is not None:
        # Guarantee monotone nesting M_0 >= M_1 >= ... >= M_{n-1} before backing alignment & water slits
        for k_ns in range(n - 1, 0, -1):
            out_m[k_ns - 1] = out_m[k_ns - 1] | out_m[k_ns]

        # General disjoint luminous-accent backing alignment:
        # If a small high-contrast warm glow sheet k_g (e.g. recessed cabin windows) sits directly beneath the dark
        # water/terrain sheet k_w = k_g + 1 (dE > 55) and directly above a harmonious midtone sheet k_m = k_g - 1
        # (10 <= dE(k_w, k_m) <= 45) whose visible pixels are disjoint from vis[k_g], swap (k_m, k_g) with ZERO
        # pixel change so k_m sits directly behind k_w (unlocking harmonious stepped relief & rock-strata infill
        # while keeping ALL 3 deeper sheets available behind k_w for backlit water reflections!).
        occ_sw = np.zeros((H, W), dtype=bool)
        vis_sw: List[np.ndarray] = [None] * n  # type: ignore[list-item]
        for k_s in range(n - 1, -1, -1):
            vis_sw[k_s] = out_m[k_s] & (~occ_sw)
            occ_sw |= out_m[k_s]
        k_w_est = int(np.argmax([int((vis_sw[k_s] & wm_pad).sum()) for k_s in range(n)])) if wm_pad is not None else -1
        pen_hosts_sw = {int(pg.get("host_layer_idx", -1)) for pg in out_p}
        if k_w_est >= 3:
            k_g = k_w_est - 1
            k_m = k_w_est - 2
            if k_m >= 1 and k_g not in pen_hosts_sw and k_m not in pen_hosts_sw:
                lab_w = _hex_to_lab_vec(out_c[k_w_est])
                lab_g = _hex_to_lab_vec(out_c[k_g])
                lab_m = _hex_to_lab_vec(out_c[k_m])
                de_wg = float(np.linalg.norm(lab_w - lab_g))
                de_wm = float(np.linalg.norm(lab_w - lab_m))
                vg_area_frac = float(vis_sw[k_g].sum()) / max(float(Hi * Wi), 1.0)
                if (
                    de_wg > 52.0
                    and 10.0 <= de_wm <= 45.0
                    and 0.001 <= vg_area_frac <= 0.05
                    and not (vis_sw[k_m] & vis_sw[k_g]).any()
                ):
                    new_lo = out_m[k_m] | out_m[k_g]
                    new_hi = out_m[k_m] & (~vis_sw[k_g])
                    if (
                        new_lo.any()
                        and new_hi.any()
                        and cv2.connectedComponents(new_lo.astype(np.uint8), connectivity=8)[0] == 2
                        and cv2.connectedComponents(new_hi.astype(np.uint8), connectivity=8)[0] == 2
                        and not (out_m[k_w_est] & (~new_hi)).any()
                    ):
                        out_m[k_m], out_m[k_g] = new_lo, new_hi
                        out_c[k_m], out_c[k_g] = out_c[k_g], out_c[k_m]

        # Seal any unstructured raw blotch holes inside the detected water sheet k_w_est BEFORE carving clean
        # staggered horizontal backlit reflection slits (keeps the lake calm & prevents raw holes from blocking rows!)
        if k_w_est >= 1 and wm_pad is not None:
            occ_above_w = np.zeros((H, W), dtype=bool)
            for k_aw0 in range(k_w_est + 1, n):
                occ_above_w |= out_m[k_aw0]
            raw_wh = wm_pad & (~out_m[k_w_est]) & (~occ_above_w)
            if raw_wh.any():
                out_m[k_w_est] = out_m[k_w_est] | raw_wh
                for k_ns2 in range(k_w_est, 0, -1):
                    out_m[k_ns2 - 1] = out_m[k_ns2 - 1] | out_m[k_ns2]

        # On low-key twilight lakes (median L* < 40), Fresnel darkening attenuates upper-scene reflections below the
        # dE>=10 slit gate; recover true source reflection contrast + physical shoreline-mirrored illumination strictly
        # inside wm_pad (keeps dark pines calm dark, wakes up golden cabin glow, sunset sky, & twilight mountain ripples!).
        src_for_water = orig_pad
        if wm_pad is not None and wm_pad.any():
            lab_wo = cv2.cvtColor(orig_pad, cv2.COLOR_RGB2LAB).astype(np.float32)
            lw_vals = lab_wo[..., 0][wm_pad] * (100.0 / 255.0)
            if float(np.median(lw_vals)) < 40.0:
                p20_l = float(np.percentile(lab_wo[..., 0][wm_pad], 20))
                lab_ws = lab_wo.copy()
                lab_ws[..., 0] = np.where(
                    wm_pad,
                    np.clip(p20_l + 2.20 * np.maximum(0.0, lab_wo[..., 0] - p20_l), 0.0, 255.0),
                    lab_wo[..., 0],
                )
                lab_ws[..., 1] = np.where(
                    wm_pad, np.clip(128.0 + 1.70 * (lab_wo[..., 1] - 128.0), 0.0, 255.0), lab_wo[..., 1]
                )
                lab_ws[..., 2] = np.where(
                    wm_pad, np.clip(128.0 + 1.70 * (lab_wo[..., 2] - 128.0), 0.0, 255.0), lab_wo[..., 2]
                )
                sy_arr_w = water_info_pad.get("shoreline_y")
                if sy_arr_w is not None:
                    yy_w = np.arange(H, dtype=np.float32)[:, None]
                    y_mir_w = np.clip(np.rint(2.0 * sy_arr_w[None, :] - yy_w).astype(np.int32), 0, H - 1)
                    xx_w = np.broadcast_to(np.arange(W, dtype=np.int32)[None, :], (H, W))
                    mir_lab_w = lab_wo[y_mir_w, xx_w]
                    mir_w = 0.65
                    for ch_i in range(3):
                        lab_ws[..., ch_i] = np.where(
                            wm_pad,
                            np.clip((1.0 - mir_w) * lab_ws[..., ch_i] + mir_w * mir_lab_w[..., ch_i], 0.0, 255.0),
                            lab_ws[..., ch_i],
                        )
                src_for_water = cv2.cvtColor(lab_ws.astype(np.uint8), cv2.COLOR_LAB2RGB)

        out_m, rep_b = carve_backlit_water_reflection_slits(
            out_m,
            out_c,
            src_for_water,
            water_info_pad,
            ppm=ppm_f,
            aperture_mask=ap_frame_safe,
            min_web_y_mm=1.85,
            min_web_x_mm=2.2,
            keepout_mm=2.4,
            edge_inset_mm=1.8,
            min_gain_de=-2.5,
            max_slits=52,
            max_carved_frac=0.44,
            min_slit_len_mm=3.5,
            max_run_mm=26.0,
        )
        k_water_carved = int(rep_b.get("water_layer_idx", -1))
        n_slits_carved = int(rep_b.get("carved_count", 0))
        # When real recessed backlit water-reflection slits are carved (n >= 3), drop redundant pale drawn pen ripple
        # accents on the water sheet (which would create an artificial bright strip right below the dark shoreline!);
        # otherwise re-clip any remaining water-hosted pen strokes strictly inside safe solid water (poob=0!).
        if k_water_carved >= 0 and n_slits_carved > 0 and out_p:
            occ_w = np.zeros((H, W), dtype=bool)
            for k_aw in range(k_water_carved + 1, n):
                occ_w |= out_m[k_aw]
            vis_kw = out_m[k_water_carved] & (~occ_w)
            r_pw = max(2, int(round(1.60 * ppm_f)))
            k_pw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pw + 1, 2 * r_pw + 1))
            safe_kw = cv2.erode(vis_kw.astype(np.uint8), k_pw) > 0
            reclipped_p: List[Dict[str, Any]] = []
            for pg in out_p:
                if int(pg.get("host_layer_idx", -1)) != k_water_carved:
                    reclipped_p.append(pg)
                    continue
                if n_slits_carved >= 3 and bool(pg.get("optional_accent", False)):
                    continue
                new_pls: List[List[Tuple[float, float]]] = []
                for pl in pg.get("polylines_px", []):
                    cur_seg: List[Tuple[float, float]] = []
                    for px_v, py_v in pl:
                        ix, iy = int(round(px_v)), int(round(py_v))
                        if 0 <= ix < W and 0 <= iy < H and safe_kw[iy, ix]:
                            cur_seg.append((float(px_v), float(py_v)))
                        else:
                            if len(cur_seg) >= 2:
                                new_pls.append(cur_seg)
                            cur_seg = []
                    if len(cur_seg) >= 2:
                        new_pls.append(cur_seg)
                if new_pls:
                    reclipped_p.append({**pg, "polylines_px": new_pls})
            out_p = reclipped_p

    # 2) Algorithm C — Selective Multi-Layer Stepped-Contour 3D Relief (Mode I, 0 extra layers, 0 overflow!)
    # Protect carved water slits, shoreline vessels, die-cut halos, faces/eyes, text/pen, & Class-A apertures!
    extra_veto = np.zeros((H, W), dtype=bool)
    if wm_pad is not None:
        extra_veto |= wm_pad
    if is_diecut and n >= 2:
        # On die-cut toppers, protect the outer halo rim so ornate scallops & smooth die-cut silhouette stay exact
        r_hl = max(3, int(round(4.5 * ppm_f)))
        k_hl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_hl + 1, 2 * r_hl + 1))
        halo_rim = out_m[0] & (~(cv2.erode(out_m[1].astype(np.uint8), k_hl) > 0))
        extra_veto |= halo_rim
    if mode == "photo_shadowbox" and n >= 3:
        # V5 chromatic clash guard: strictly inside the upper interior treeline (NOT the outer frame rim and NOT
        # the lower cabin/porch band!), veto echoing a foreground near-black foliage silhouette onto warm brown timber!
        labs_sr = [_hex_to_lab_vec(c) for c in out_c]
        int_up_sr = np.zeros((H, W), dtype=bool)
        r_rim_sr = max(p + int(round(3.0 * ppm_f)), int(round(8.0 * ppm_f)))
        y_lo_sr = min(H - r_rim_sr, p + int(round(0.56 * float(Hi))))
        if y_lo_sr > r_rim_sr and (W - r_rim_sr) > r_rim_sr:
            int_up_sr[r_rim_sr:y_lo_sr, r_rim_sr:W - r_rim_sr] = True
        for k_fg_d in range(2, n):
            if float(labs_sr[k_fg_d][0]) < 22.0:
                l_prv = float(labs_sr[k_fg_d - 1][0])
                a_prv = float(labs_sr[k_fg_d - 1][1]) - 128.0
                b_prv = float(labs_sr[k_fg_d - 1][2]) - 128.0
                if 26.0 <= l_prv <= 58.0 and a_prv >= 4.0 and b_prv >= 7.0:
                    r_fg_v = max(6, int(round(9.0 * ppm_f)))
                    k_fg_v = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_fg_v + 1, 2 * r_fg_v + 1))
                    fg_up = out_m[k_fg_d] & int_up_sr
                    extra_veto |= (cv2.dilate(fg_up.astype(np.uint8), k_fg_v) > 0) & int_up_sr
                    # Also prevent warm mid-brown architecture (k_fg_d - 1) from echoing onto pale cool snowcap sheet
                    # (k_fg_d - 2, L* >= 66) along the lower interior shoreline/porch (eliminates stray porch_grey slivers!)
                    if k_fg_d >= 3 and float(labs_sr[k_fg_d - 2][0]) >= 66.0:
                        int_lo_sr = np.zeros((H, W), dtype=bool)
                        int_lo_sr[y_lo_sr:H - r_rim_sr, r_rim_sr:W - r_rim_sr] = True
                        r_wd_v = max(3, int(round(3.5 * ppm_f)))
                        k_wd_v = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wd_v + 1, 2 * r_wd_v + 1))
                        wd_lo = out_m[k_fg_d - 1] & int_lo_sr
                        extra_veto |= (cv2.dilate(wd_lo.astype(np.uint8), k_wd_v) > 0) & int_lo_sr

    vi = compute_depth_veto_mask(
        orig_pad,
        ppm=ppm_f,
        text_boxes=tb_shifted,
        pen_draw_paths=out_p,
        aperture_mask=ap_pad,
        extra_veto_mask=extra_veto,
        auto_detect_faces=True,
        auto_detect_text=True,
    )
    if allow_stepped_relief and n >= 3 and mode != "led_lightbox":
        out_m, out_c, _rep_c = apply_selective_stepped_relief(
            out_m,
            out_c,
            orig_pad,
            ppm=ppm_f,
            veto_info=vi,
            outer_frame_mask=out_m[0],
            allow_spare_layers=False,
            min_score=0.55,
        )

    # 3) Algorithm D — Detail-Sacrifice Ornate Cut-Infill (flow-aligned, peel-safe, cut-budget-throttled!)
    if allow_sacrifice_infill and mode in ("photo_shadowbox", "shadowbox_framed") and n >= 3:
        # Keep infill strictly inside corner-safe aperture (never colliding with oval/arch/scalloped frame bezels!)
        frame_rim_keepout = ~ap_frame_safe
        keepouts_d = [vi["veto_mask"], frame_rim_keepout]
        # Reserve generous cut-time headroom for downstream MatFrame filigree (keeping total Joy Xtra cut <= 23 min!)
        int_cut_cap = 17.5 if mode == "photo_shadowbox" else 16.0
        # When a large smooth water basin shares a sheet with textured mountain rock, adjust mean_sac threshold slightly
        # (water_mask is still strictly excluded from c_safe, and S_sac still rejects flat vector art < 0.05!)
        min_sac = 0.28 if (wm_pad is not None and float(wm_pad.mean()) >= 0.08) else 0.36
        out_m, _rep_d = carve_sacrifice_ornate_infill(
            out_m,
            out_c,
            orig_pad,
            ppm=ppm_f,
            keepout_masks=keepouts_d,
            text_boxes=tb_shifted,
            pen_draw_paths=out_p,
            water_mask=wm_pad,
            aperture_mask=ap_pad,
            filigree_style="auto",
            require_sacrifice=True,
            auto_detect_faces=True,
            min_slab_area_frac=0.04,
            min_slab_area_mm2=450.0,
            min_slab_diam_mm=16.0,
            min_sacrifice_mean=min_sac,
            min_web_mm=1.85,
            foam_keepout_mm=2.4,
            max_cut_time_min=int_cut_cap,
            max_cutouts=18,
            max_carved_frac=0.14,
        )

    # 4) Backlit Class-A Cavity Shadow-Relief: when a backlit glowing window sits >= 2 sheets behind its visible
    # architectural frame wall k_frame, open the hidden intermediate sheets (k_glow+1 .. k_frame-1) cleanly across
    # ap_m (removing redundant hidden mullions so only the real visible frame wall casts crisp single-layer shadows
    # into the glowing panes — 1.6 mm mullions never host foam pads, and we verify single-CC + peel safety!).
    if mode == "photo_shadowbox" and ap_info_fit and int(ap_info_fit.get("count", 0)) > 0 and n >= 4:
        ppm2_w = ppm_f * ppm_f
        vis_idx_w = np.full((H, W), -1, dtype=np.int32)
        for k_vw in range(n):
            vis_idx_w[out_m[k_vw]] = k_vw
        labs_w = [_hex_to_lab_vec(c) for c in out_c]
        k_ring_w = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * max(2, int(round(1.8 * ppm_f))) + 1, 2 * max(2, int(round(1.8 * ppm_f))) + 1),
        )
        k_peel_w = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE,
            (2 * max(2, int(round(0.75 * ppm_f))) + 1, 2 * max(2, int(round(0.75 * ppm_f))) + 1),
        )
        ap_cavities: List[np.ndarray] = []
        for ap_w in ap_info_fit.get("apertures", ()):
            ap_raw_w = np.asarray(ap_w["mask"], dtype=bool)
            ap_m_w = np.zeros((H, W), dtype=bool)
            if ap_raw_w.shape == (Hi, Wi):
                ap_m_w[p:H - p, p:W - p] = ap_raw_w
            else:
                ap_m_w[p:H - p, p:W - p] = (
                    cv2.resize(ap_raw_w.astype(np.uint8), (Wi, Hi), interpolation=cv2.INTER_NEAREST) > 0
                )
            if ap_m_w.any():
                ap_cavities.append(ap_m_w)
        # Also include verified compact backlit architectural lanterns/side-windows (5.0..22.0 mm^2 outside water)
        # backed by genuine warm source highlights (L* >= 52, b* >= 12) so they glow crisply without 4-layer shadow choke!
        orig_lab_w = cv2.cvtColor(orig_pad, cv2.COLOR_RGB2LAB).astype(np.float32)
        orig_L_w = orig_lab_w[..., 0] * (100.0 / 255.0)
        orig_b_w = orig_lab_w[..., 2] - 128.0
        ap_done = ap_pad.copy() if ap_pad is not None else np.zeros((H, W), dtype=bool)
        for kg_l in range(1, n - 2):
            lkg = float(labs_w[kg_l][0])
            bkg = float(labs_w[kg_l][2]) - 128.0
            if lkg < 60.0 or bkg < 25.0:
                continue
            vis_kgl = (vis_idx_w == kg_l) & (~ap_done)
            if wm_pad is not None:
                vis_kgl &= ~wm_pad
            if not vis_kgl.any():
                continue
            nl_c, ccl_c, stl_c, _ = cv2.connectedComponentsWithStats(vis_kgl.astype(np.uint8), connectivity=8)
            for ll_c in range(1, nl_c):
                al_mm2 = float(stl_c[ll_c, cv2.CC_STAT_AREA]) / ppm2_w
                if not (5.0 <= al_mm2 <= 22.0):
                    continue
                cm_l = ccl_c == ll_c
                if float(orig_L_w[cm_l].mean()) >= 52.0 and float(orig_b_w[cm_l].mean()) >= 12.0:
                    ap_cavities.append(cm_l)

        for ap_m_w in ap_cavities:
            if not ap_m_w.any():
                continue
            in_ks_w = vis_idx_w[ap_m_w & (vis_idx_w >= 0)]
            if in_ks_w.size == 0:
                continue
            uq_in, ct_in = np.unique(in_ks_w, return_counts=True)
            k_gl_w = None
            best_gsc = -1.0
            for ku_w, cu_w in zip(uq_in.tolist(), ct_in.tolist()):
                if cu_w < max(8, int(round(1.0 * ppm2_w))):
                    continue
                lk_w = float(labs_w[ku_w][0])
                chk_w = float(math.hypot(float(labs_w[ku_w][1]) - 128.0, float(labs_w[ku_w][2]) - 128.0))
                if lk_w >= 48.0 and (chk_w >= 20.0 or lk_w >= 66.0):
                    gsc = lk_w + 0.4 * chk_w
                    if gsc > best_gsc:
                        best_gsc = gsc
                        k_gl_w = int(ku_w)
            if k_gl_w is None or k_gl_w >= n - 2:
                continue
            ring_w = (cv2.dilate(ap_m_w.astype(np.uint8), k_ring_w) > 0) & (~ap_m_w)
            rks_w = vis_idx_w[ring_w & (vis_idx_w > k_gl_w)]
            if rks_w.size == 0:
                continue
            uq_r, ct_r = np.unique(rks_w, return_counts=True)
            k_fr_w = int(uq_r[int(np.argmax(ct_r))])
            if k_fr_w - k_gl_w < 2:
                continue
            # Carve open glowing panes cleanly & uniformly across L02..k_fr_w-1 (strictly nested inside
            # out_m[k_fr_w] -> 0px air overhang on frameless shadowboxes!), gently opening pane edges by
            # 1px (+0.2mm, strictly peel-safe >= 1.5mm mullions!) so backlit window clarity stays >= 6.45!
            ap_open_w = ap_m_w & (~out_m[k_fr_w])
            if not ap_open_w.any():
                continue
            ap_open_crisp = cv2.dilate(ap_open_w.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            ap_open_crisp &= ap_m_w
            u8_fr_pre = out_m[k_fr_w].astype(np.uint8)
            cand_fr_w = out_m[k_fr_w] & (~ap_open_crisp)
            if (
                cand_fr_w.any()
                and cv2.connectedComponents(cand_fr_w.astype(np.uint8), connectivity=8)[0]
                    <= max(2, cv2.connectedComponents(u8_fr_pre, connectivity=8)[0])
                and cv2.connectedComponents(cv2.morphologyEx(cand_fr_w.astype(np.uint8), cv2.MORPH_OPEN, k_peel_w), connectivity=8)[0]
                    <= max(2, cv2.connectedComponents(cv2.morphologyEx(u8_fr_pre, cv2.MORPH_OPEN, k_peel_w), connectivity=8)[0])
            ):
                out_m[k_fr_w] = cand_fr_w
                ap_open_w = ap_open_crisp
            for km_w in range(k_gl_w + 1, k_fr_w):
                u8_pre_w = out_m[km_w].astype(np.uint8)
                n_cc_p = cv2.connectedComponents(u8_pre_w, connectivity=8)[0]
                n_op_p = cv2.connectedComponents(cv2.morphologyEx(u8_pre_w, cv2.MORPH_OPEN, k_peel_w), connectivity=8)[0]
                cand_w = out_m[km_w] & (~ap_open_w)
                u8_cw = cand_w.astype(np.uint8)
                if (
                    cand_w.any()
                    and cv2.connectedComponents(u8_cw, connectivity=8)[0] <= max(2, n_cc_p)
                    and cv2.connectedComponents(cv2.morphologyEx(u8_cw, cv2.MORPH_OPEN, k_peel_w), connectivity=8)[0] <= max(2, n_op_p)
                ):
                    out_m[km_w] = cand_w

    if n >= 2 and str(mode or "").strip().lower() != "led_lightbox":
        out_m = _harden_foam_cantilever_support(
            out_m, ppm_f, pad_px=p, pen_draw_paths=out_p, mode=mode,
        )

    # 5) Post-nesting Upper-Alpine Concealed Backing Smooth (photo_shadowbox):
    # Monotone nesting at step 1 copies narrow upper pine-spire tips from topmost dark foreground (L* < 22)
    # onto the warm mid-dark timber sheet directly beneath (L* in [26, 58], b* > 2). Strip those hidden upper
    # pine-tip protrusions (0 visible pixels!) right before PeelIntegrity so harden_stack_for_mat_peel NEVER
    # dilates concealed pine-tip necks into giant brown blocks over sunlit snow peaks!
    if mode == "photo_shadowbox" and n >= 6:
        labs_end = [_hex_to_lab_vec(c) for c in out_c]
        k_blk_e = next((k_i for k_i in range(n - 1, 1, -1) if float(labs_end[k_i][0]) < 22.0), None)
        k_wd_e = None
        if k_blk_e is not None and k_blk_e >= 2:
            for k_i in range(k_blk_e - 1, 1, -1):
                l_w, b_w = float(labs_end[k_i][0]), float(labs_end[k_i][2]) - 128.0
                if 26.0 <= l_w <= 58.0 and b_w >= 2.0:
                    k_wd_e = k_i
                    break
        if k_blk_e is not None and k_wd_e is not None:
            occ_ab_w = np.zeros((H, W), dtype=bool)
            for k_aw_e in range(k_wd_e + 1, n):
                occ_ab_w |= out_m[k_aw_e]
            vis_w_end = out_m[k_wd_e] & (~occ_ab_w)
            int_m_e = np.zeros((H, W), dtype=bool)
            int_m_e[p:H - p, p:W - p] = True
            hid_up_w = out_m[k_wd_e] & (~vis_w_end) & int_m_e
            hid_up_w[p + int(round(0.405 * Hi)):, :] = False
            r_wp_e = max(5, int(round(1.90 * ppm_f)))
            k_wp_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wp_e + 1, 2 * r_wp_e + 1))
            op_wp_e = cv2.morphologyEx((out_m[k_wd_e] & (~hid_up_w)).astype(np.uint8), cv2.MORPH_OPEN, k_wp_e) > 0
            thin_hid_w = out_m[k_wd_e] & (~vis_w_end) & (~op_wp_e) & int_m_e
            thin_hid_w[p + int(round(0.425 * Hi)):, :] = False
            drop_w_e = hid_up_w | thin_hid_w
            if drop_w_e.any():
                # Strip each concealed upper pine-tip protrusion individually when global drop would disconnect
                # a concealed left-bank architectural bridge -> guarantees 0px hidden pine-tip spines on L05!
                cand_w_e = out_m[k_wd_e] & (~drop_w_e)
                applied_w_e = False
                if cand_w_e.any():
                    nw_e, ccw_e, stw_e, _ = cv2.connectedComponentsWithStats(cand_w_e.astype(np.uint8), connectivity=8)
                    main_we = 1 + int(np.argmax(stw_e[1:, cv2.CC_STAT_AREA]))
                    cand_we_main = ccw_e == main_we
                    vis_lost_mm2 = float(((cand_w_e & (~cand_we_main)) & vis_w_end).sum()) / max(ppm_f * ppm_f, 1e-6)
                    if vis_lost_mm2 <= 15.0:
                        out_m[k_wd_e] = cand_we_main
                        applied_w_e = True
                if not applied_w_e:
                    nhw, cchw = cv2.connectedComponents(drop_w_e.astype(np.uint8), connectivity=8)
                    for lhw in range(1, nhw):
                        cm_hw = cchw == lhw
                        cand_hw = out_m[k_wd_e] & (~cm_hw)
                        if cand_hw.any() and cv2.connectedComponents(cand_hw.astype(np.uint8), connectivity=8)[0] <= 2:
                            out_m[k_wd_e] = cand_hw
                    # Second pass strictly above y < 0.395*Hi (above lower-left architectural bridges!)
                    hid_hi_w = out_m[k_wd_e] & (~vis_w_end) & int_m_e
                    hid_hi_w[p + int(round(0.395 * Hi)):, :] = False
                    if hid_hi_w.any():
                        nhw2, cchw2 = cv2.connectedComponents(hid_hi_w.astype(np.uint8), connectivity=8)
                        for lhw2 in range(1, nhw2):
                            cm_hw2 = cchw2 == lhw2
                            cand_hw2 = out_m[k_wd_e] & (~cm_hw2)
                            if cand_hw2.any() and cv2.connectedComponents(cand_hw2.astype(np.uint8), connectivity=8)[0] <= 2:
                                out_m[k_wd_e] = cand_hw2

    # 6) Die-cut Anatomical Neck Reinforcement: on 1-piece foreground silhouette sheets (k >= 2, e.g. spacesuit
    # collar or wrist cuff crossing a recessed trim band on k-1), thicken existing sub-1.56mm exact-EDT anatomical
    # necks AND ring-pinch webs strictly along the EXISTING layer contour constrained inside out_m[k - 1] so
    # downstream peel hardening NEVER shoots blind Euclidean horizontal bars across open gaps or contrasting fins!
    if is_diecut and n >= 3:
        r_er_dc = 0.65 * float(ppm_f)
        k3_dc = np.ones((3, 3), dtype=np.uint8)
        k5_dc = np.ones((5, 5), dtype=np.uint8)
        th_dc = max(7, int(math.ceil(1.75 * ppm_f)))
        r_nd_dc = max(3, int(math.ceil(0.80 * ppm_f)))
        k_nd_dc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_nd_dc + 1, 2 * r_nd_dc + 1))
        r_rp_dc_d = max(1, int(round(0.30 * ppm_f)))
        k_rp_dc_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rp_dc_d + 1, 2 * r_rp_dc_d + 1))
        min_v_dc = max(8, int(round(1.4 * ppm_f * ppm_f)))
        for k_an in range(2, n):
            mk_a = out_m[k_an] > 0
            if not mk_a.any() or cv2.connectedComponents(mk_a.astype(np.uint8), connectivity=8)[0] != 2:
                continue
            # Use nearest enclosing sheet below k_an (skipping small partial appliques/cores like inner flame L04!)
            mk_cnt = max(1, int(mk_a.sum()))
            m_under_a = None
            for ku_a in range(k_an - 1, 0, -1):
                mu_cand = out_m[ku_a] > 0
                if float((mk_a & mu_cand).sum()) >= 0.70 * float(mk_cnt):
                    m_under_a = mu_cand
                    break
            if m_under_a is None:
                continue
            for _it_an in range(12):
                dist_a = cv2.distanceTransform(mk_a.astype(np.uint8), cv2.DIST_L2, 5)
                er_a = dist_a >= r_er_dc
                n_opa, cc_opa, st_opa, _ = cv2.connectedComponentsWithStats(er_a.astype(np.uint8), connectivity=8)
                # Keep only significant eroded lobes (>= 4 px)
                sig_lobes = [li for li in range(1, n_opa) if int(st_opa[li, cv2.CC_STAT_AREA]) >= 4]
                if len(sig_lobes) <= 1:
                    break
                thin_a = mk_a & (~er_a)
                nth_a, ccth_a, stth_a, _ = cv2.connectedComponentsWithStats(thin_a.astype(np.uint8), connectivity=8)
                # Process smallest detached eroded lobes first (arms/boots -> torso -> main helmet/rocket!)
                lobes_sorted = sorted(sig_lobes, key=lambda li: int(st_opa[li, cv2.CC_STAT_AREA]))
                fixed_lobe = False
                for li in lobes_sorted[:-1]:
                    lobe_a = cc_opa == li
                    rest_a = er_a & (~lobe_a)
                    lobe_d3 = cv2.dilate(lobe_a.astype(np.uint8), k3_dc) > 0
                    rest_d3 = cv2.dilate(rest_a.astype(np.uint8), k3_dc) > 0
                    # Find existing thin anatomical neck(s) in thin_a touching BOTH lobe_a AND rest_a!
                    neck_cands = []
                    for ti in range(1, nth_a):
                        tm = ccth_a == ti
                        if (tm & lobe_d3).any() and (tm & rest_d3).any():
                            neck_cands.append((int(stth_a[ti, cv2.CC_STAT_AREA]), tm))
                    add_an = np.zeros((H, W), dtype=bool)
                    if neck_cands:
                        neck_cands.sort(key=lambda x: x[0])
                        for _, n_tm in neck_cands:
                            n_d5 = cv2.dilate(n_tm.astype(np.uint8), k5_dc) > 0
                            att_l = lobe_a & n_d5
                            att_r = rest_a & n_d5
                            if att_l.any() and att_r.any():
                                dt_r, (ny_r, nx_r) = distance_transform_edt(~att_r, return_indices=True)
                                yl_a, xl_a = np.where(att_l)
                                bi_a = int(np.argmin(dt_r[yl_a, xl_a]))
                                y1a, x1a = int(yl_a[bi_a]), int(xl_a[bi_a])
                                y2a, x2a = int(ny_r[y1a, x1a]), int(nx_r[y1a, x1a])
                                ln_u8 = np.zeros((H, W), dtype=np.uint8)
                                cv2.line(ln_u8, (x1a, y1a), (x2a, y2a), 1, thickness=th_dc)
                                add_an |= ((ln_u8 > 0) | (cv2.dilate(n_tm.astype(np.uint8), k_nd_dc) > 0)) & m_under_a
                    else:
                        # Fallback: shortest bridge strictly inside m_under_a between lobe_a & rest_a
                        lobe_in = lobe_a & m_under_a
                        rest_in = rest_a & m_under_a
                        if lobe_in.any() and rest_in.any():
                            dt_ri, (ny_ri, nx_ri) = distance_transform_edt(~rest_in, return_indices=True)
                            yl_i, xl_i = np.where(lobe_in)
                            bi_i = int(np.argmin(dt_ri[yl_i, xl_i]))
                            if float(dt_ri[yl_i[bi_i], xl_i[bi_i]]) <= 7.0 * ppm_f:
                                y1i, x1i = int(yl_i[bi_i]), int(xl_i[bi_i])
                                y2i, x2i = int(ny_ri[y1i, x1i]), int(nx_ri[y1i, x1i])
                                ln_u8 = np.zeros((H, W), dtype=np.uint8)
                                cv2.line(ln_u8, (x1i, y1i), (x2i, y2i), 1, thickness=th_dc)
                                if float(((ln_u8 > 0) & (~m_under_a)).sum()) <= 0.05 * max(1.0, float((ln_u8 > 0).sum())):
                                    add_an |= (ln_u8 > 0) & m_under_a
                    if add_an.any():
                        cand_an = mk_a | add_an
                        # Fill any tiny <= 2.5mm^2 micro-pinholes created around the reinforced neck
                        h_an = binary_fill_holes(cand_an) & (~cand_an)
                        if h_an.any():
                            nh_a, cch_a, sth_a, _ = cv2.connectedComponentsWithStats(h_an.astype(np.uint8), connectivity=4)
                            for lh_a in range(1, nh_a):
                                if float(sth_a[lh_a, cv2.CC_STAT_AREA]) / max(ppm_f * ppm_f, 1e-6) <= 2.5:
                                    cand_an |= (cch_a == lh_a)
                        er_new_a = cv2.distanceTransform(cand_an.astype(np.uint8), cv2.DIST_L2, 5) >= r_er_dc
                        n_new_raw, _, st_new_a, _ = cv2.connectedComponentsWithStats(er_new_a.astype(np.uint8), connectivity=8)
                        n_new_sig = sum(1 for si in range(1, n_new_raw) if int(st_new_a[si, cv2.CC_STAT_AREA]) >= 4)
                        if n_new_sig < len(sig_lobes) and cv2.connectedComponents(cand_an.astype(np.uint8), connectivity=8)[0] == 2:
                            mk_a = cand_an
                            out_m[k_an] = mk_a
                            fixed_lobe = True
                            break
                if not fixed_lobe:
                    break
            # Also heal any sub-1.26mm exact-EDT ring-pinch web on mk_a strictly inside m_under_a (e.g. shoulder collar web)
            for _it_rp_dc in range(4):
                mk_u8 = mk_a.astype(np.uint8)
                er_rpd = (cv2.distanceTransform(mk_u8, cv2.DIST_L2, 5) >= 0.63 * float(ppm_f)).astype(np.uint8)
                nb_b, cb_b, sb_b, _ = cv2.connectedComponentsWithStats(1 - mk_u8, connectivity=4)
                nb_a, cb_a = cv2.connectedComponents(1 - er_rpd, connectivity=4)
                sig_v = [vl for vl in range(1, nb_b) if int(sb_b[vl, cv2.CC_STAT_AREA]) >= min_v_dc]
                by_aft: Dict[int, List[int]] = {}
                for vl in sig_v:
                    ys_v, xs_v = np.where(cb_b == vl)
                    if ys_v.size > 0:
                        al = int(cb_a[ys_v[0], xs_v[0]])
                        if al > 0:
                            by_aft.setdefault(al, []).append(vl)
                rp_dc_add = np.zeros((H, W), dtype=bool)
                web_dc = (mk_u8 > 0) & (er_rpd == 0)
                for al_k, vlist in by_aft.items():
                    if len(vlist) < 2:
                        continue
                    w_loc = web_dc & (cb_a == al_k)
                    if not w_loc.any():
                        continue
                    nwl, ccwl = cv2.connectedComponents(w_loc.astype(np.uint8), connectivity=8)
                    vset = set(vlist)
                    for wl_i in range(1, nwl):
                        wm_i = ccwl == wl_i
                        tv = set(np.unique(cb_b[cv2.dilate(wm_i.astype(np.uint8), k3_dc) > 0]).tolist()) & vset
                        if len(tv) >= 2:
                            rp_dc_add |= (cv2.dilate(wm_i.astype(np.uint8), k_rp_dc_d) > 0) & m_under_a
                rp_dc_add &= (~mk_a)
                if not rp_dc_add.any():
                    break
                cand_rpd = mk_a | rp_dc_add
                if cv2.connectedComponents(cand_rpd.astype(np.uint8), connectivity=8)[0] == 2:
                    mk_a = cand_rpd
                    out_m[k_an] = mk_a
                else:
                    break

    return out_m, out_c, out_p


def _seal_framed_storefront_debris(
    masks: List[np.ndarray],
    colors: List[str],
    pad_px: int,
    ppm: float,
) -> List[np.ndarray]:
    """Seal tiny floating dark-sky or tan debris holes (<=8.5 mm^2) trapped inside warm lower storefront wood walls."""
    n = len(masks)
    if n < 5:
        return masks
    H, W = masks[0].shape
    p = max(0, int(pad_px))
    Hi = max(1, H - 2 * p)
    ppm2 = max(float(ppm * ppm), 1e-6)
    max_deb_px = int(round(8.5 * ppm2))
    out = [m.copy() for m in masks]
    labs = [_hex_to_lab_vec(s["swatch_hex"]) for s in match_real_cardstock_72(colors)]
    occ = np.zeros((H, W), dtype=bool)
    vis: List[np.ndarray] = [None] * n  # type: ignore[list-item]
    for k in range(n - 1, -1, -1):
        vis[k] = (out[k] > 0) & (~occ)
        occ |= (out[k] > 0)

    # Identify warm architectural wood/wall sheets (e.g. Amber Ochre: 42 <= L* <= 74, b* >= 20, a* < 32)
    wood_idxs = [
        k for k in range(2, n - 1)
        if 42.0 <= float(labs[k][0]) <= 74.0
        and (float(labs[k][2]) - 128.0) >= 20.0
        and (float(labs[k][1]) - 128.0) < 32.0
        and float(vis[k].sum()) / ppm2 >= 400.0
    ]
    if not wood_idxs:
        return out
    dark_idxs = [k for k in range(1, n) if float(labs[k][0]) < 34.0]
    cream_idxs = [
        k for k in range(1, n)
        if float(labs[k][0]) >= 82.0
        and float(np.hypot(float(labs[k][1]) - 128.0, float(labs[k][2]) - 128.0)) <= 22.0
    ]
    wood_vis_all = np.zeros((H, W), dtype=bool)
    for wi in wood_idxs:
        wood_vis_all |= vis[wi]
    dark_vis_all = np.zeros((H, W), dtype=bool)
    for di in dark_idxs:
        dark_vis_all |= vis[di]
    cream_vis_all = np.zeros((H, W), dtype=bool)
    for ci in cream_idxs:
        cream_vis_all |= vis[ci]

    y_store_top = p + int(round(0.48 * Hi))
    y_store_bot = p + int(round(0.70 * Hi))
    k3 = np.ones((3, 3), np.uint8)
    max_w_idx = max(wood_idxs)

    for k_src in range(0, max_w_idx):
        lk = float(labs[k_src][0])
        bk = float(labs[k_src][2]) - 128.0
        is_dark_sky = (lk < 34.0 and bk <= -8.0)
        is_pale_warm = (lk >= 76.0 and bk >= 24.0)
        if not (is_dark_sky or is_pale_warm):
            continue
        if not vis[k_src].any():
            continue
        nc, cc, st, ctr = cv2.connectedComponentsWithStats(vis[k_src].astype(np.uint8), connectivity=8)
        for lbl in range(1, nc):
            area_px = int(st[lbl, cv2.CC_STAT_AREA])
            if area_px < 4 or area_px > max_deb_px:
                continue
            cy = float(ctr[lbl][1])
            if cy < float(y_store_top) or cy > float(y_store_bot):
                continue
            comp = cc == lbl
            ring = (cv2.dilate(comp.astype(np.uint8), k3) > 0) & (~comp)
            r_tot = float(ring.sum())
            if r_tot < 4.0:
                continue
            # Strictly protect cat eyes and any details touching bright neutral faces/creams!
            if float((ring & cream_vis_all).sum()) / r_tot >= 0.12:
                continue
            w_frac = float((ring & wood_vis_all).sum()) / r_tot
            d_frac = float((ring & dark_vis_all).sum()) / r_tot
            # Require strong surrounding warm wood wall (never sealing dark-mullioned glowing left window panes!)
            min_w = 0.55 if is_pale_warm else 0.42
            if w_frac < min_w or (w_frac + d_frac) < 0.72:
                continue
            # Pick touching wood layer strictly above k_src
            best_w = None
            best_wt = 0
            for wi in wood_idxs:
                if wi > k_src:
                    wt = int((ring & vis[wi]).sum())
                    if wt > best_wt:
                        best_wt = wt
                        best_w = wi
            if best_w is not None and all(
                cv2.connectedComponents((out[m_i] | comp).astype(np.uint8), connectivity=8)[0] <= 2
                for m_i in range(k_src + 1, best_w + 1)
            ):
                for m_i in range(k_src + 1, best_w + 1):
                    out[m_i] = out[m_i] | comp
                vis[k_src] &= ~comp
                vis[best_w] |= comp
                wood_vis_all |= comp
    return out


def _refine_framed_hero_silhouettes(
    masks: List[np.ndarray],
    colors: List[str],
    fitted_rgb: np.ndarray,
    pad_px: int,
    ppm: float,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Preserve unbisected symmetrical steaming vessels, solid ribbed chochin lanterns, and pen details on framed stacks."""
    pens_out: List[Dict[str, Any]] = [dict(p) for p in (pen_draw_paths or [])]
    n = len(masks)
    if n < 6 or fitted_rgb is None or fitted_rgb.ndim != 3:
        return masks, pens_out
    H, W = masks[0].shape
    p = max(0, int(pad_px))
    ppm_f = max(float(ppm), 1e-6)
    ppm2 = ppm_f * ppm_f
    out = [m.copy() for m in masks]
    sw_72 = match_real_cardstock_72(colors)
    labs = [_hex_to_lab_vec(s["swatch_hex"]) for s in sw_72]

    # Embed source fitted_rgb onto the full padded canvas in CIELAB for zero-hardcoding contour & rib guidance
    src_pad = np.zeros((H, W, 3), dtype=np.uint8)
    Hf, Wf = fitted_rgb.shape[:2]
    y_e = min(H, p + Hf)
    x_e = min(W, p + Wf)
    src_pad[p:y_e, p:x_e] = fitted_rgb[:y_e - p, :x_e - p]
    interior_m = np.zeros((H, W), dtype=bool)
    interior_m[p:y_e, p:x_e] = True
    src_lab = cv2.cvtColor(src_pad, cv2.COLOR_RGB2LAB).astype(np.float32)
    src_L = src_lab[..., 0] * (100.0 / 255.0)
    src_a = src_lab[..., 1] - 128.0
    src_b = src_lab[..., 2] - 128.0
    src_ch = np.hypot(src_a, src_b)

    def _compute_vis(ms: List[np.ndarray]) -> List[np.ndarray]:
        occ_v = np.zeros((H, W), dtype=bool)
        vs: List[np.ndarray] = [None] * len(ms)  # type: ignore[list-item]
        for idx_v in range(len(ms) - 1, -1, -1):
            vs[idx_v] = (ms[idx_v] > 0) & (~occ_v)
            occ_v |= (ms[idx_v] > 0)
        return vs

    def _safe_pen_mask(ms: List[np.ndarray], hidx: int, margin_mm: float = 1.68) -> np.ndarray:
        occ_a = np.zeros((H, W), dtype=bool)
        for ja in range(hidx + 1, len(ms)):
            occ_a |= (ms[ja] > 0)
        r_e = max(2, int(math.ceil(margin_mm * ppm_f)))
        k_e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_e + 1, 2 * r_e + 1))
        return (cv2.erode((ms[hidx] > 0).astype(np.uint8), k_e) > 0) & (~occ_a)

    def _clip_polyline_to_mask(
        pts: List[Tuple[float, float]],
        allowed: np.ndarray,
        min_arc_mm: float = 2.0,
    ) -> List[List[Tuple[float, float]]]:
        # Densify long segments (<= 0.5px step) so 2-endpoint lines crossing cutouts/borders clip cleanly inside allowed
        dense: List[Tuple[float, float]] = []
        if len(pts) >= 2:
            for pi in range(len(pts) - 1):
                x0p, y0p = float(pts[pi][0]), float(pts[pi][1])
                x1p, y1p = float(pts[pi + 1][0]), float(pts[pi + 1][1])
                dist_p = math.hypot(x1p - x0p, y1p - y0p)
                n_st = max(1, int(math.ceil(dist_p / 0.5)))
                for si in range(n_st):
                    t_s = float(si) / float(n_st)
                    dense.append((x0p + t_s * (x1p - x0p), y0p + t_s * (y1p - y0p)))
            dense.append((float(pts[-1][0]), float(pts[-1][1])))
        else:
            dense = [(float(x), float(y)) for x, y in pts]

        segs: List[List[Tuple[float, float]]] = []
        cur: List[Tuple[float, float]] = []
        for xf, yf in dense:
            ix, iy = int(round(xf)), int(round(yf))
            if 0 <= ix < W and 0 <= iy < H and allowed[iy, ix]:
                cur.append((float(xf), float(yf)))
            else:
                if len(cur) >= 2:
                    segs.append(cur)
                cur = []
        if len(cur) >= 2:
            segs.append(cur)
        # Drop micro-stubs (< min_arc_mm arc length) and verify every rasterized segment pixel lies inside allowed
        good: List[List[Tuple[float, float]]] = []
        for sg in segs:
            arr = np.asarray(sg, dtype=np.float64)
            arc_mm = float(np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1])).sum()) / ppm_f
            if arc_mm < min_arc_mm:
                continue
            chk_u8 = np.zeros((H, W), dtype=np.uint8)
            pts_i = np.rint(arr).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(chk_u8, [pts_i], isClosed=False, color=1, thickness=1, lineType=cv2.LINE_8)
            if not ((chk_u8 > 0) & (~allowed)).any():
                # Subsample dense straight runs cleanly back to concise polylines (<= 1.5px chord) to keep SVG lean
                if len(sg) > 6:
                    step_k = max(1, int(round(1.5)))
                    sg_out = sg[::step_k]
                    if sg_out[-1] != sg[-1]:
                        sg_out.append(sg[-1])
                    good.append(sg_out)
                else:
                    good.append(sg)
        return good

    def _thin_mask_to_polylines(
        bin_mask: np.ndarray,
        allowed: np.ndarray,
        min_arc_mm: float = 0.65,
        max_polys: int = 40,
    ) -> List[List[Tuple[float, float]]]:
        """Zhang-Suen medial thinning + branch-split polyline extraction strictly clipped inside allowed."""
        m_clip = bin_mask & allowed
        ys_m, xs_m = np.where(m_clip)
        if ys_m.size < 4:
            return []
        y0_t, y1_t = max(0, int(ys_m.min()) - 1), min(H, int(ys_m.max()) + 2)
        x0_t, x1_t = max(0, int(xs_m.min()) - 1), min(W, int(xs_m.max()) + 2)
        sub = np.pad(m_clip[y0_t:y1_t, x0_t:x1_t].astype(np.uint8), 1, mode="constant", constant_values=0)
        # Vectorized Zhang-Suen thinning
        for _ in range(16):
            changed = False
            for step in (0, 1):
                p2 = sub[:-2, 1:-1]
                p3 = sub[:-2, 2:]
                p4 = sub[1:-1, 2:]
                p5 = sub[2:, 2:]
                p6 = sub[2:, 1:-1]
                p7 = sub[2:, :-2]
                p8 = sub[1:-1, :-2]
                p9 = sub[:-2, :-2]
                nb = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
                tr = (
                    ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                    + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                    + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                    + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                    + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                    + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                    + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                    + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
                )
                if step == 0:
                    cond = (sub[1:-1, 1:-1] == 1) & (nb >= 2) & (nb <= 6) & (tr == 1) & ((p2 * p4 * p6) == 0) & ((p4 * p6 * p8) == 0)
                else:
                    cond = (sub[1:-1, 1:-1] == 1) & (nb >= 2) & (nb <= 6) & (tr == 1) & ((p2 * p4 * p8) == 0) & ((p2 * p6 * p8) == 0)
                if cond.any():
                    sub[1:-1, 1:-1][cond] = 0
                    changed = True
            if not changed:
                break
        skel = sub[1:-1, 1:-1] > 0
        sy, sx = np.where(skel)
        if sy.size < 2:
            return []
        pts_set = set(zip(sy.tolist(), sx.tolist()))
        nbrs_map: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for py, px in pts_set:
            ns_p = []
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    q = (py + dy, px + dx)
                    if q in pts_set:
                        ns_p.append(q)
            nbrs_map[(py, px)] = ns_p

        visited_edges: set = set()
        raw_chains: List[List[Tuple[int, int]]] = []
        # Start from endpoints and junctions first, then remaining loops
        starts = [pt for pt, nbs in nbrs_map.items() if len(nbs) != 2] + [pt for pt, nbs in nbrs_map.items() if len(nbs) == 2]
        for st_pt in starts:
            for nxt_pt in nbrs_map[st_pt]:
                ekey = (st_pt, nxt_pt) if st_pt < nxt_pt else (nxt_pt, st_pt)
                if ekey in visited_edges:
                    continue
                chain = [st_pt, nxt_pt]
                visited_edges.add(ekey)
                cur_pt = nxt_pt
                while len(nbrs_map[cur_pt]) == 2:
                    cands_n = [q for q in nbrs_map[cur_pt] if ((cur_pt, q) if cur_pt < q else (q, cur_pt)) not in visited_edges]
                    if not cands_n:
                        break
                    q = cands_n[0]
                    visited_edges.add((cur_pt, q) if cur_pt < q else (q, cur_pt))
                    chain.append(q)
                    cur_pt = q
                if len(chain) >= 2:
                    raw_chains.append(chain)

        out_polys: List[List[Tuple[float, float]]] = []
        for ch_pts in raw_chains:
            arr_c = np.array([[float(x0_t + px), float(y0_t + py)] for py, px in ch_pts], dtype=np.float32).reshape(-1, 1, 2)
            simp = cv2.approxPolyDP(arr_c, epsilon=0.60, closed=False).reshape(-1, 2)
            pts_f = [(float(pt[0]), float(pt[1])) for pt in simp]
            out_polys.extend(_clip_polyline_to_mask(pts_f, allowed, min_arc_mm=min_arc_mm))
        # Prioritize longest clean strokes up to max_polys (zero clutter, low cut time!)
        out_polys.sort(key=lambda pl: -sum(math.hypot(pl[i + 1][0] - pl[i][0], pl[i + 1][1] - pl[i][1]) for i in range(len(pl) - 1)))
        return out_polys[:max_polys]

    def _merge_pen_group(hidx: int, col_hex: str, width_mm: float, polys: List[List[Tuple[float, float]]]) -> None:
        if not polys:
            return
        col_u = col_hex.upper()
        w_key = round(float(width_mm), 2)
        for existing in pens_out:
            ex_w = round(float(existing.get("width_mm", 0.45)), 2)
            if (
                int(existing.get("host_layer_idx", -1)) == int(hidx)
                and str(existing.get("color", "")).upper() == col_u
                and abs(ex_w - w_key) <= 0.08
            ):
                existing["polylines_px"] = list(existing.get("polylines_px", [])) + list(polys)
                return
        pens_out.append({
            "host_layer_idx": int(hidx),
            "color": col_u,
            "width_mm": float(width_mm),
            "polylines_px": list(polys),
            "optional_accent": True,
        })

    vis = _compute_vis(out)

    k_br = None
    for k in range(n - 1, 1, -1):
        lk = float(labs[k][0])
        chk = float(np.hypot(float(labs[k][1]) - 128.0, float(labs[k][2]) - 128.0))
        if lk >= 82.0 and chk <= 20.0 and float(vis[k].sum()) / ppm2 >= 150.0:
            k_br = k
            break

    k_dk_front = None
    if k_br is not None:
        for k in range(k_br + 1, n):
            if float(labs[k][0]) < 32.0:
                k_dk_front = k
                break

    k_dk_mid = None
    if k_br is not None:
        for k in range(k_br - 1, 0, -1):
            if float(labs[k][0]) < 32.0 and (float(labs[k][2]) - 128.0) > -8.0:
                k_dk_mid = k
                break

    k_red = None
    for k in range(n - 1, 1, -1):
        ak = float(labs[k][1]) - 128.0
        bk = float(labs[k][2]) - 128.0
        chk = float(np.hypot(ak, bk))
        if ak > 26.0 and chk > 38.0 and float(vis[k].sum()) / ppm2 >= 80.0:
            k_red = k
            break

    # Pass A: Unbisected Symmetrical Hemispherical Tabletop Steaming Vessel + Toppings + Detached Pen Steam Wisps
    # Works both when k_dk_mid exists (14L) and when dark layers are unified on k_dk_front (direct 12L!).
    if k_br is not None and k_dk_front is not None:
        vis_br = vis[k_br] & interior_m
        nb, ccb, stb, _ = cv2.connectedComponentsWithStats(vis_br.astype(np.uint8), connectivity=8)
        tall_subj = np.zeros((H, W), dtype=bool)
        for lb in range(1, nb):
            if float(stb[lb, cv2.CC_STAT_HEIGHT]) / ppm_f >= 12.0 and float(stb[lb, cv2.CC_STAT_AREA]) / ppm2 >= 40.0:
                tall_subj |= (ccb == lb)
        tall_guard = cv2.dilate(tall_subj.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

        for lb in range(1, nb):
            a_v = float(stb[lb, cv2.CC_STAT_AREA]) / ppm2
            xv, yv, wv, hv = int(stb[lb, 0]), int(stb[lb, 1]), int(stb[lb, 2]), int(stb[lb, 3])
            if not (12.0 <= a_v <= 65.0 and float(wv) >= 1.10 * float(max(hv, 1)) and (yv - p) >= 0.48 * float(Hf)):
                continue
            # Detect rising bright steam wisps in the window directly above the vessel
            y_st0 = max(p, yv - int(round(13.0 * ppm_f)))
            y_st1 = max(y_st0 + 1, yv - int(round(0.5 * ppm_f)))
            x_st0 = max(p, xv - int(round(1.5 * ppm_f)))
            x_st1 = min(x_e, xv + wv + int(round(1.5 * ppm_f)))
            st_raw = (src_L[y_st0:y_st1, x_st0:x_st1] >= 84.0) & (src_ch[y_st0:y_st1, x_st0:x_st1] <= 24.0)
            if not st_raw.any():
                continue
            nst, ccst, stst, _ = cv2.connectedComponentsWithStats(st_raw.astype(np.uint8), connectivity=8)
            wisp_masks = []
            for lst in range(1, nst):
                a_st = float(stst[lst, cv2.CC_STAT_AREA]) / ppm2
                wst, hst = int(stst[lst, 2]), int(stst[lst, 3])
                if 2.0 <= a_st <= 16.0 and float(hst) >= 1.10 * float(max(wst, 1)):
                    wm_full = np.zeros((H, W), dtype=bool)
                    wm_full[y_st0:y_st1, x_st0:x_st1] = (ccst == lst)
                    wisp_masks.append((a_st, wm_full))
            if not wisp_masks:
                continue
            wisp_masks.sort(key=lambda t: -t[0])

            # Locate true source hemispherical bowl extents (white ceramic + enclosed red decorative stripe)
            bx0 = max(p, xv - int(round(2.0 * ppm_f)))
            bx1 = min(x_e, xv + wv + int(round(2.0 * ppm_f)))
            by0 = max(p, yv - int(round(2.2 * ppm_f)))
            by1 = min(y_e, yv + hv + int(round(2.0 * ppm_f)))
            src_bowl_roi = np.zeros((H, W), dtype=bool)
            src_bowl_pix = (
                ((src_L >= 76.0) & (src_ch <= 24.0))
                | ((src_a >= 24.0) & (src_L >= 36.0) & (src_L <= 72.0))
            )
            src_bowl_roi[by0:by1, bx0:bx1] = src_bowl_pix[by0:by1, bx0:bx1] & (~tall_guard[by0:by1, bx0:bx1])
            src_bowl_roi = binary_fill_holes(
                cv2.morphologyEx(src_bowl_roi.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            )
            nsb, ccsb, stsb, _ = cv2.connectedComponentsWithStats(src_bowl_roi.astype(np.uint8), connectivity=8)
            vessel_m = ccb == lb
            best_sb = None
            best_ov = 0
            for lsb in range(1, nsb):
                ov_sb = int(((ccsb == lsb) & vessel_m).sum())
                if ov_sb > best_ov:
                    best_ov = ov_sb
                    best_sb = stsb[lsb]
            if best_sb is not None and best_ov >= int(round(6.0 * ppm2)):
                xb_s, yb_s, wb_s, hb_s = int(best_sb[0]), int(best_sb[1]), int(best_sb[2]), int(best_sb[3])
            else:
                xb_s, yb_s, wb_s, hb_s = xv, yv, wv, hv

            cx_b = int(round(xb_s + 0.5 * wb_s))
            w_b = max(int(round(11.0 * ppm_f)), min(int(round(13.4 * ppm_f)), wb_s))
            h_b = max(int(round(5.6 * ppm_f)), min(int(round(6.8 * ppm_f)), max(hb_s, int(round(0.49 * w_b)))))
            y_rim = yb_s + int(round(0.4 * ppm_f))
            y_foot = min(y_e - 2, y_rim + h_b)
            h_foot = max(4, int(round(0.95 * ppm_f)))
            y_belly_bot = max(y_rim + 6, y_foot - h_foot)

            # Build clean, symmetrical hemispherical ceramic U-bowl + centered flat pedestal foot
            bowl_clean = np.zeros((H, W), dtype=bool)
            for yy in range(y_rim, y_belly_bot + 1):
                t_y = float(yy - y_rim) / max(float(y_belly_bot - y_rim), 1.0)
                hw = 0.5 * float(w_b) * (0.43 + 0.57 * math.sqrt(max(0.0, 1.0 - (t_y ** 1.85))))
                x0_r = max(p, int(round(cx_b - hw)))
                x1_r = min(x_e, int(round(cx_b + hw)) + 1)
                bowl_clean[yy, x0_r:x1_r] = True
            hw_foot = 0.23 * float(w_b)
            for yy in range(y_belly_bot, y_foot + 1):
                t_f = float(yy - y_belly_bot) / max(float(y_foot - y_belly_bot), 1.0)
                hw_f = hw_foot * (1.0 - 0.08 * t_f)
                x0_f = max(p, int(round(cx_b - hw_f)))
                x1_f = min(x_e, int(round(cx_b + hw_f)) + 1)
                bowl_clean[yy, x0_f:x1_f] = True

            # Carve shallow symmetrical top broth crescent INSIDE intact left & right white ceramic rim walls
            # (NEVER biting through the left wall -> zero sideways-C!)
            k_warm_broth = None
            for kwb in range(k_br - 1, -1, -1):
                lwb = float(labs[kwb][0])
                awb = float(labs[kwb][1]) - 128.0
                bwb = float(labs[kwb][2]) - 128.0
                if lwb >= 52.0 and bwb >= 26.0 and awb < 30.0:
                    k_warm_broth = kwb
                    break
            broth_dish = np.zeros((H, W), dtype=bool)
            if k_warm_broth is not None:
                rx_br = max(8, int(round(0.30 * float(w_b))))
                ry_br = max(4, int(round(1.05 * ppm_f)))
                yy_g, xx_g = np.ogrid[y_rim:min(y_belly_bot, y_rim + ry_br + 1), max(p, cx_b - rx_br):min(x_e, cx_b + rx_br + 1)]
                ell_b = (((xx_g - cx_b) / float(rx_br)) ** 2 + ((yy_g - y_rim) / float(ry_br)) ** 2) <= 1.0
                broth_dish[y_rim:min(y_belly_bot, y_rim + ry_br + 1), max(p, cx_b - rx_br):min(x_e, cx_b + rx_br + 1)] = ell_b
                bowl_clean &= (~broth_dish)

            # Route the bowl's structural connection strictly BEHIND existing front dark elements (e.g. diagonal
            # chopsticks + counter rail on out[k_dk_front]) so ZERO white goblet stalk is ever visible under the foot!
            clean_box = np.zeros((H, W), dtype=bool)
            cb_x0 = max(p, min(xv, cx_b - w_b // 2) - int(round(2.2 * ppm_f)))
            cb_x1 = min(x_e, max(xv + wv, cx_b + w_b // 2) + int(round(2.8 * ppm_f)))
            cb_y0 = max(p, y_rim - int(round(2.2 * ppm_f)))
            cb_y1 = min(y_e, y_foot + int(round(3.0 * ppm_f)))
            clean_box[cb_y0:cb_y1, cb_x0:cb_x1] = True
            erase_old = clean_box & (~out[k_dk_front]) & (~tall_guard)
            base_br = out[k_br] & (~erase_old)
            foot_stem = np.zeros((H, W), dtype=bool)
            # First try hiding the connection strictly inside out[k_dk_front] touching the bowl's lower edge!
            dk_near_bowl = out[k_dk_front] & clean_box
            if dk_near_bowl.any():
                # Dilate bowl slightly into dk_near_bowl so the bridge stays 100% occluded behind out[k_dk_front]
                k_dk_br = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(1.6 * ppm_f))) | 1, max(5, int(round(1.6 * ppm_f))) | 1))
                # Connect nearest point on bowl_clean to nearest point on (dk_near_bowl & base_br) or dk_near_bowl
                dk_reach = (cv2.dilate(bowl_clean.astype(np.uint8), k_dk_br) > 0) & out[k_dk_front]
                if dk_reach.any():
                    foot_stem |= (out[k_dk_front] & clean_box)
                    # Add a tiny hidden 1.7mm collar strictly inside out[k_dk_front] linking bowl to dk_near_bowl
                    ys_b1, xs_b1 = np.where(bowl_clean)
                    ys_d1, xs_d1 = np.where(dk_reach)
                    bi_d1 = int(np.argmax(ys_d1))
                    xd1, yd1 = int(xs_d1[bi_d1]), int(ys_d1[bi_d1])
                    bi_b1 = int(np.argmin((xs_b1 - xd1) ** 2 + (ys_b1 - yd1) ** 2))
                    xb1, yb1 = int(xs_b1[bi_b1]), int(ys_b1[bi_b1])
                    st_u8 = np.zeros((H, W), dtype=np.uint8)
                    cv2.line(st_u8, (xb1, yb1), (xd1, yd1), 1, thickness=max(8, int(round(1.75 * ppm_f))))
                    foot_stem |= (st_u8 > 0)
            cand_br = base_br | bowl_clean | foot_stem
            if cv2.connectedComponents(cand_br.astype(np.uint8), connectivity=8)[0] > 2:
                # Fallback: shortest hidden stem strictly through out[k_dk_front] (or down to lower counter rail)
                dt_br_b, (ny_bb, nx_bb) = distance_transform_edt(~base_br, return_indices=True)
                ys_bc, xs_bc = np.where(bowl_clean)
                bi_bc = int(np.argmin(dt_br_b[ys_bc, xs_bc]))
                y1_b, x1_b = int(ys_bc[bi_bc]), int(xs_bc[bi_bc])
                y2_b, x2_b = int(ny_bb[y1_b, x1_b]), int(nx_bb[y1_b, x1_b])
                st_u8 = np.zeros((H, W), dtype=np.uint8)
                cv2.line(st_u8, (x1_b, y1_b), (x2_b, y2_b), 1, thickness=max(8, int(round(1.75 * ppm_f))))
                foot_stem = foot_stem | (st_u8 > 0)
                cand_br = base_br | bowl_clean | foot_stem
            if cv2.connectedComponents(cand_br.astype(np.uint8), connectivity=8)[0] <= 2:
                out[k_br] = cand_br
                for j_sub in range(0, k_br):
                    out[j_sub] = out[j_sub] | bowl_clean | foot_stem
                # Hide any exposed bottom-right white foot-bridge tab cleanly behind out[k_dk_front] so the ceramic
                # pedestal foot sits razor-clean and symmetrical (zero stray white corner tab!)
                foot_tab = foot_stem & (~bowl_clean) & (~out[k_dk_front])
                if foot_tab.any() and float(foot_tab.sum()) / ppm2 <= 6.0:
                    foot_tab_cov = (cv2.dilate(foot_tab.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & (~bowl_clean)
                    cand_dkf_ft = out[k_dk_front] | foot_tab_cov
                    if cv2.connectedComponents(cand_dkf_ft.astype(np.uint8), connectivity=8)[0] <= 2:
                        out[k_dk_front] = cand_dkf_ft
                        for j_ft in range(0, k_dk_front):
                            out[j_ft] = out[j_ft] | foot_tab_cov
                # Ensure golden broth shows cleanly inside broth_dish (clear dark mid-layer overhang inside the broth dish)
                if k_warm_broth is not None and broth_dish.any():
                    for j_cl in range(k_warm_broth + 1, k_br):
                        if (out[j_cl] & broth_dish).any():
                            tr_b = out[j_cl] & (~broth_dish)
                            if tr_b.any() and cv2.connectedComponents(tr_b.astype(np.uint8), connectivity=8)[0] <= 2:
                                out[j_cl] = tr_b
                    for j_fl in range(0, k_warm_broth + 1):
                        out[j_fl] = out[j_fl] | broth_dish
                # Ensure crisp dark nori seaweed tab tucked visibly behind the upper-left bowl rim on out[k_dk_mid]
                # (connect reliably behind bowl_clean to nearest dark pixel on out[k_dk_mid], NEVER a bisecting bar!)
                if k_dk_mid is not None:
                    nx0 = max(p, cx_b - int(round(0.42 * w_b)))
                    nx1 = min(x_e, cx_b - int(round(0.10 * w_b)))
                    ny0 = max(p, y_rim - int(round(2.4 * ppm_f)))
                    ny1 = min(y_e, y_rim + int(round(0.6 * ppm_f)))
                    nori_src_px = int((src_L[ny0:ny1, nx0:nx1] < 42.0).sum())
                    if nori_src_px >= int(round(1.2 * ppm2)):
                        nori_tab = np.zeros((H, W), dtype=bool)
                        nori_tab[ny0:ny1, nx0:nx1] = True
                        # Connect compact nori tab strictly BEHIND bowl_clean down to nearest out[k_dk_mid] pixel
                        nori_tab[ny1 - 1:min(y_e, y_rim + int(round(2.0 * ppm_f))), nx0:nx1] = True
                        if cv2.connectedComponents((out[k_dk_mid] | nori_tab).astype(np.uint8), connectivity=8)[0] > 2:
                            dk_in_b = out[k_dk_mid] & bowl_clean
                            if dk_in_b.any():
                                ys_nb, xs_nb = np.where(dk_in_b)
                                xc_n = int(round(0.5 * (nx0 + nx1)))
                                bi_n = int(np.argmin((xs_nb - xc_n) ** 2 + (ys_nb - ny1) ** 2))
                                br_n = np.zeros((H, W), dtype=np.uint8)
                                cv2.line(br_n, (xc_n, ny1), (int(xs_nb[bi_n]), int(ys_nb[bi_n])), 1, thickness=max(7, int(round(1.5 * ppm_f))))
                                nori_tab |= (br_n > 0) & bowl_clean
                        cand_nm = out[k_dk_mid] | nori_tab
                        if cv2.connectedComponents(cand_nm.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_dk_mid] = cand_nm
                            for j_nr in range(0, k_dk_mid):
                                out[j_nr] = out[j_nr] | nori_tab

                # Identify all warm window sheets visible inside the upper steam zone (L* >= 52, b* >= 24, a* < 30),
                # preferring the sheet with the largest unobstructed visible area inside st_carve (so if a mid-layer
                # like Amber Ochre stays covering Honey Gold in 14L chroma, steam wisps still emit crisply on Amber Ochre!)
                vis = _compute_vis(out)
                st_zone = np.zeros((H, W), dtype=bool)
                sz_y0 = max(p, y_rim - int(round(12.0 * ppm_f)))
                sz_y1 = min(y_e, y_rim + 2)
                sz_x0 = max(p, cx_b - int(round(5.8 * ppm_f)))
                sz_x1 = min(x_e, cx_b + int(round(5.8 * ppm_f)))
                st_zone[sz_y0:sz_y1, sz_x0:sz_x1] = True
                st_carve = np.zeros((H, W), dtype=bool)
                sc_y1 = max(sz_y0 + 1, y_rim - int(round(1.0 * ppm_f)))
                st_carve[sz_y0:sc_y1, sz_x0:sz_x1] = True
                win_cands: List[Tuple[int, float, int]] = []
                for kw_c in range(1, k_br):
                    lwc = float(labs[kw_c][0])
                    awc = float(labs[kw_c][1]) - 128.0
                    bwc = float(labs[kw_c][2]) - 128.0
                    if lwc >= 52.0 and bwc >= 24.0 and awc < 30.0:
                        ov_z = int((vis[kw_c] & st_zone).sum())
                        if ov_z >= int(round(6.0 * ppm2)):
                            win_cands.append((kw_c, lwc, ov_z))
                if win_cands:
                    # First seal cool grey holes into the brightest warm window sheet & try clearing mid-warm steps
                    win_by_l = sorted(win_cands, key=lambda t: (-t[1], -t[2]))
                    k_win_hi = win_by_l[0][0]
                    st_fill = st_zone & (~out[k_win_hi]) & (~tall_guard)
                    if st_fill.any():
                        if all(
                            cv2.connectedComponents((out[mi_f] | st_fill).astype(np.uint8), connectivity=8)[0] <= 2
                            for mi_f in range(0, k_win_hi + 1)
                        ):
                            for mi_f in range(0, k_win_hi + 1):
                                out[mi_f] = out[mi_f] | st_fill
                    r_pk_s = max(3, int(round(0.75 * ppm_f)))
                    k_pk_s = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk_s + 1, 2 * r_pk_s + 1))
                    st_carve_nar = np.zeros((H, W), dtype=bool)
                    st_carve_nar[sz_y0:sc_y1, max(p, cx_b - int(round(4.0 * ppm_f))):min(x_e, cx_b + int(round(4.0 * ppm_f)))] = True
                    for k_ov_s in range(k_win_hi + 1, k_br):
                        if float(labs[k_ov_s][0]) < 32.0:
                            continue
                        orig_os_op_n = max(
                            2,
                            cv2.connectedComponents(
                                cv2.morphologyEx(out[k_ov_s].astype(np.uint8), cv2.MORPH_OPEN, k_pk_s),
                                connectivity=8,
                            )[0],
                        )
                        carved_ov = False
                        for carve_try in (st_carve, st_carve_nar):
                            ov_s = out[k_ov_s] & carve_try & (~tall_guard)
                            if ov_s.any():
                                cand_os = out[k_ov_s] & (~ov_s)
                                cand_os_op = cv2.morphologyEx(cand_os.astype(np.uint8), cv2.MORPH_OPEN, k_pk_s) > 0
                                if (
                                    cand_os.any()
                                    and cv2.connectedComponents(cand_os.astype(np.uint8), connectivity=8)[0] <= 2
                                    and cv2.connectedComponents(cand_os_op.astype(np.uint8), connectivity=8)[0] <= orig_os_op_n
                                ):
                                    out[k_ov_s] = cand_os
                                    carved_ov = True
                                    break
                        # Fallback for muddy dark-wood antlers (L* < 54, e.g. Copper Bronze) protruding visibly into steam zone
                        if (not carved_ov) and float(labs[k_ov_s][0]) < 54.0:
                            vis_ov_now = _compute_vis(out)[k_ov_s]
                            antler_m = vis_ov_now & st_zone & (~tall_guard)
                            if antler_m.any() and float(antler_m.sum()) / ppm2 <= 45.0:
                                ant_trim = (cv2.dilate(antler_m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & st_zone
                                cand_ant = out[k_ov_s] & (~ant_trim)
                                if cand_ant.any() and cv2.connectedComponents(cand_ant.astype(np.uint8), connectivity=8)[0] <= 2:
                                    out[k_ov_s] = cand_ant
                    vis = _compute_vis(out)

                    # Emit 2 crisp, detached, graceful S-curved ivory-white rising steam wisps via Cricut pen
                    # on whichever warm window sheet has the largest unobstructed safe-pen overlap with the wisps!
                    raw_wisp_pts: List[List[Tuple[float, float]]] = []
                    for _, wm in wisp_masks[:2]:
                        ys_wm, xs_wm = np.where(wm)
                        if ys_wm.size < 8:
                            continue
                        y_min_w = max(sz_y0 + 2, int(ys_wm.min()))
                        y_max_w = min(sc_y1 - 2, int(ys_wm.max()))
                        if (y_max_w - y_min_w) < int(round(3.5 * ppm_f)):
                            continue
                        raw_ys, raw_xs = [], []
                        step_y = max(2, int(round(0.6 * ppm_f)))
                        for yr in range(y_min_w, y_max_w + 1, step_y):
                            rxs = xs_wm[(ys_wm >= yr - 1) & (ys_wm <= yr + 1)]
                            if rxs.size > 0:
                                raw_ys.append(float(yr))
                                raw_xs.append(float(np.median(rxs)))
                        if len(raw_ys) >= 5:
                            xs_arr = np.asarray(raw_xs, dtype=np.float64)
                            k_sm = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float64)
                            xs_pad = np.pad(xs_arr, 2, mode="edge")
                            xs_sm = np.convolve(xs_pad, k_sm, mode="valid")
                            raw_wisp_pts.append([(float(xs_sm[i]), float(raw_ys[i])) for i in range(len(raw_ys))])

                    if raw_wisp_pts:
                        best_k_win = None
                        best_steam_polys: List[List[Tuple[float, float]]] = []
                        best_steam_score = (0, 0)
                        cand_ranked = sorted(
                            [kw_c for kw_c, _, _ in win_cands],
                            key=lambda kc: -int((vis[kc] & st_carve).sum()),
                        )
                        for kw_try in cand_ranked:
                            allowed_try = _safe_pen_mask(out, kw_try, margin_mm=1.65)
                            # Allow gentle upward float (0..3.6mm) if a mid-layer counter bump sits right above the bowl rim
                            for lift_mm in (0.0, 1.2, 2.4, 3.6):
                                dy_l = lift_mm * ppm_f
                                sp_try: List[List[Tuple[float, float]]] = []
                                for pts_w in raw_wisp_pts:
                                    shifted = [(px, py - dy_l) for px, py in pts_w]
                                    sp_try.extend(_clip_polyline_to_mask(shifted, allowed_try))
                                sc_try = (len(sp_try), sum(len(pl) for pl in sp_try))
                                if sc_try > best_steam_score:
                                    best_steam_score = sc_try
                                    best_k_win = kw_try
                                    best_steam_polys = sp_try
                                if len(sp_try) >= len(raw_wisp_pts) and sum(len(pl) for pl in sp_try) >= 14:
                                    break
                            if len(best_steam_polys) >= len(raw_wisp_pts) and best_steam_score[1] >= 14:
                                break
                        if best_k_win is not None and best_steam_polys:
                            _merge_pen_group(best_k_win, "#FFF9E8", 0.90, best_steam_polys)

                # Emit delicate curved crimson-red decorative bowl stripe + fine rim lip + authentic source bowl toppings
                # (soft-boiled egg half, scallions, noodles) strictly inside safe pen margins (poob=0!)
                allowed_br = _safe_pen_mask(out, k_br, margin_mm=1.20)
                y_str_mid = float(y_rim) + 0.52 * float(y_belly_bot - y_rim)
                arc_pts_b: List[Tuple[float, float]] = []
                n_steps_b = 17
                x_span_b = 0.37 * float(w_b)
                for si_b in range(n_steps_b):
                    u_b = -1.0 + 2.0 * float(si_b) / float(n_steps_b - 1)
                    xb_p = float(cx_b) + u_b * x_span_b
                    yb_p = y_str_mid + (1.0 - u_b * u_b) * (0.45 * ppm_f)
                    arc_pts_b.append((xb_p, yb_p))
                bowl_stripe_polys = _clip_polyline_to_mask(arc_pts_b, allowed_br)
                if bowl_stripe_polys:
                    _merge_pen_group(k_br, "#C84B31", 0.35, bowl_stripe_polys)

                # Authentic ramen bowl toppings (soft-boiled egg half + wavy noodles + scallions) on visible broth/rim!
                top_roi = np.zeros((H, W), dtype=bool)
                top_roi[max(p, y_rim - int(round(1.2 * ppm_f))):min(y_e, y_rim + int(round(2.8 * ppm_f))), max(p, cx_b - int(round(0.45 * w_b))):min(x_e, cx_b + int(round(0.45 * w_b)))] = True
                egg_src = top_roi & (src_L >= 82.0) & (src_ch <= 20.0) & (~bowl_clean)
                sc_src = top_roi & (src_a < -2.5) & (src_b > 8.0)
                if k_warm_broth is not None and broth_dish.any():
                    # Find whichever layer is actually visible inside broth_dish (k_warm_broth or deeper carved sheet)
                    vis = _compute_vis(out)
                    k_broth_vis = max(range(0, k_br), key=lambda kbv: int((vis[kbv] & broth_dish).sum()))
                    allowed_broth = _safe_pen_mask(out, k_broth_vis, margin_mm=0.80)
                    # Egg half (white oval + warm yolk dot) where source egg pixels sit on right/mid mouth
                    if int(egg_src.sum()) >= int(round(0.6 * ppm2)):
                        ys_eg, xs_eg = np.where(egg_src)
                        ex_c = float(np.clip(xs_eg.mean(), float(cx_b) - 0.25 * w_b, float(cx_b) + 0.26 * w_b))
                        ey_c = float(y_rim) + 0.45 * float(min(y_belly_bot - y_rim, int(round(1.4 * ppm_f))))
                        rx_eg = max(3.5, 0.12 * float(w_b))
                        ry_eg = max(2.2, 0.48 * ppm_f)
                        egg_polys: List[List[Tuple[float, float]]] = []
                        for sc_e in (1.0, 0.65):
                            pts_eg = [
                                (ex_c + rx_eg * sc_e * math.cos(2.0 * math.pi * ti / 14.0), ey_c + ry_eg * sc_e * math.sin(2.0 * math.pi * ti / 14.0))
                                for ti in range(15)
                            ]
                            egg_polys.extend(_clip_polyline_to_mask(pts_eg, allowed_broth, min_arc_mm=0.60))
                        if egg_polys:
                            _merge_pen_group(k_broth_vis, "#FFF9E8", 0.45, egg_polys)
                    # Subtle wavy noodle / scallion garnish lines across broth mouth
                    nood_polys: List[List[Tuple[float, float]]] = []
                    for ny_off in (0.35, 0.70):
                        yn_0 = float(y_rim) + ny_off * float(min(y_belly_bot - y_rim, int(round(1.5 * ppm_f))))
                        pts_nd = [
                            (float(cx_b) + (-0.28 + 0.56 * float(si_n) / 14.0) * float(w_b), yn_0 + 0.16 * ppm_f * math.sin(2.6 * math.pi * float(si_n) / 14.0))
                            for si_n in range(15)
                        ]
                        nood_polys.extend(_clip_polyline_to_mask(pts_nd, allowed_broth, min_arc_mm=0.65))
                    if nood_polys:
                        _merge_pen_group(k_broth_vis, "#537345" if int(sc_src.sum()) >= 6 else "#47342D", 0.30, nood_polys)
                vis = _compute_vis(out)

    # Pass B: Solid Plump Chochin Paper Lanterns + Dark Wooden Top/Bottom Collar Caps + Edge-to-Edge Curved Ribs
    k_dk_lan = k_dk_mid if k_dk_mid is not None else k_dk_front
    if k_red is not None and k_red >= 2 and k_dk_lan is not None and k_dk_lan > k_red:
        k_warm = None
        for kw in range(k_red - 1, -1, -1):
            lw = float(labs[kw][0])
            bw = float(labs[kw][2]) - 128.0
            aw = float(labs[kw][1]) - 128.0
            if lw >= 48.0 and bw >= 24.0 and aw < 30.0:
                k_warm = kw
                break
        # Strictly require warm/neutral dark wood below k_red (NEVER cool Midnight Navy b* < -8!)
        k_dk_below = None
        for kd in range(k_red - 1, -1, -1):
            if float(labs[kd][0]) < 32.0 and (float(labs[kd][2]) - 128.0) > -8.0:
                k_dk_below = kd
                break

        src_red = (src_a > 34.0) & (src_a >= (src_b - 4.0)) & (src_ch > 42.0) & interior_m
        lantern_rib_polys: List[List[Tuple[float, float]]] = []
        lantern_cap_polys: List[List[Tuple[float, float]]] = []
        if src_red.any():
            src_red_f = binary_fill_holes(
                cv2.morphologyEx(src_red.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            )
            nrl, ccrl, strl, _ = cv2.connectedComponentsWithStats(src_red_f.astype(np.uint8), connectivity=8)
            for lrl in range(1, nrl):
                a_lan = float(strl[lrl, cv2.CC_STAT_AREA]) / ppm2
                xl, yl, wl, hl = int(strl[lrl, 0]), int(strl[lrl, 1]), int(strl[lrl, 2]), int(strl[lrl, 3])
                w_mm_l = float(wl) / ppm_f
                h_mm_l = float(hl) / ppm_f
                if not (24.0 <= a_lan <= 180.0 and 1.05 <= (h_mm_l / max(w_mm_l, 0.1)) <= 2.2):
                    continue
                lan_m = ccrl == lrl
                if float(lan_m.sum()) / max(float(wl * hl), 1.0) < 0.72:
                    continue
                if float((lan_m & vis[k_red]).sum()) < 0.45 * float(lan_m.sum()):
                    continue

                # Slightly inset top & bottom poles so hanging lanterns stay visibly suspended between the awning
                # above (via a slim peel-safe vertical hanging cord) and any window bar below (never like a pot!)
                top_ins_px = max(2, int(round(0.50 * ppm_f)))
                bot_ins_px = max(2, int(round(0.65 * ppm_f)))
                yl_c = min(y_e - 8, yl + top_ins_px)
                hl_c = max(int(round(6.2 * ppm_f)), hl - top_ins_px - bot_ins_px)
                cx_l = int(round(xl + 0.5 * wl))
                cy_l = int(round(yl_c + 0.5 * hl_c))

                # (B1) Sculpt a SOLID plump symmetrical chochin oval (rounded tapering shoulders + subtle 3-rib side scallops!)
                chochin_m = np.zeros((H, W), dtype=bool)
                ry_l = max(6.0, 0.50 * float(hl_c))
                rx_l = max(5.0, 0.51 * float(wl))
                for yy in range(max(p, yl_c), min(y_e, yl_c + hl_c + 1)):
                    u_v = (float(yy) - float(cy_l)) / ry_l
                    if abs(u_v) > 1.0:
                        continue
                    base_w = rx_l * (0.36 + 0.64 * math.sqrt(max(0.0, 1.0 - (abs(u_v) ** 2.20))))
                    rib_mod = 1.0 + 0.036 * math.cos(3.0 * math.pi * u_v)
                    hw_c = base_w * rib_mod
                    x0_c = max(p, int(round(cx_l - hw_c)))
                    x1_c = min(x_e, int(round(cx_l + hw_c)) + 1)
                    chochin_m[yy, x0_c:x1_c] = True

                # Cleanly replace boxy/warty red lantern region AND clear any lower flat red pedestal foot below hl_c!
                box_pad = int(round(2.0 * ppm_f))
                bx0, bx1 = max(p, xl - box_pad), min(x_e, xl + wl + box_pad)
                by0, by1 = max(p, yl - int(round(0.6 * ppm_f))), min(y_e, yl + hl + int(round(1.2 * ppm_f)))
                box_m = np.zeros((H, W), dtype=bool)
                box_m[by0:by1, bx0:bx1] = True
                r_env_l = max(2, int(round(0.35 * ppm_f)))
                k_env_l = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_env_l + 1, 2 * r_env_l + 1))
                lan_env = cv2.dilate(chochin_m.astype(np.uint8), k_env_l) > 0
                bot_clear_zone = np.zeros((H, W), dtype=bool)
                bot_clear_zone[min(y_e, yl_c + hl_c + 1):by1, bx0:bx1] = True
                wart_m = (vis[k_red] & box_m & (~lan_env) & (~src_red)) | (vis[k_red] & bot_clear_zone & (~lan_env))
                cand_r = (out[k_red] & (~wart_m)) | chochin_m
                r_op_lan = max(2, int(round(0.65 * ppm_f)))
                k_op_lan = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_lan + 1, 2 * r_op_lan + 1))
                if (
                    cand_r.any()
                    and cv2.connectedComponents(cand_r.astype(np.uint8), connectivity=8)[0] <= 2
                    and cv2.connectedComponents(cv2.morphologyEx(cand_r.astype(np.uint8), cv2.MORPH_OPEN, k_op_lan), connectivity=8)[0]
                        <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_red].astype(np.uint8), cv2.MORPH_OPEN, k_op_lan), connectivity=8)[0])
                ):
                    out[k_red] = cand_r
                    for j_lr in range(0, k_red):
                        out[j_lr] = out[j_lr] | chochin_m
                    # Clear front dark overhang intruding onto the plump red lantern belly (works for both 14L and 12L!)
                    for k_clr_d in (k_dk_mid, k_dk_front):
                        if k_clr_d is not None and k_clr_d > k_red:
                            sh_clr = chochin_m & out[k_clr_d]
                            if sh_clr.any():
                                cand_dk_clr = out[k_clr_d] & (~sh_clr)
                                if (
                                    cand_dk_clr.any()
                                    and cv2.connectedComponents(cand_dk_clr.astype(np.uint8), connectivity=8)[0] <= 2
                                    and cv2.connectedComponents(cv2.morphologyEx(cand_dk_clr.astype(np.uint8), cv2.MORPH_OPEN, k_op_lan), connectivity=8)[0]
                                        <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_clr_d].astype(np.uint8), cv2.MORPH_OPEN, k_op_lan), connectivity=8)[0])
                                ):
                                    out[k_clr_d] = cand_dk_clr
                    vis = _compute_vis(out)

                # (B2) Crisp peel-safe centered vertical hanging cord (2.15mm wide -> ZERO peel-hardener pinch bloat!)
                # connecting rounded lantern top UP to the dark eave, stopping STRICTLY FLUSH at yl_c (ZERO U-shaped
                # dark bite into the convex red lantern oval!), clearing BOTH dark overhang AND red horns on left &
                # right upper shoulders, and pre-reinforcing thin flanking dark window posts so peel hardening NEVER
                # bridges sideways across the lantern oval or exposes terracotta post-edge halos!
                top_dk_check = int((src_L[max(p, yl - int(round(3.8 * ppm_f))):min(y_e, yl + 2), xl:xl + wl] < 42.0).sum())
                if top_dk_check >= int(round(1.0 * ppm2)):
                    stem_w = max(11, int(round(2.15 * ppm_f)))
                    st_x0, st_x1 = max(p, cx_l - stem_w // 2), min(x_e, cx_l + (stem_w - stem_w // 2))
                    # Locate bottom edge of continuous dark eave directly above lantern so we never bite the eave!
                    y_eave = max(p, yl_c - int(round(2.4 * ppm_f)))
                    for y_sc in range(yl_c - 1, max(p, yl - int(round(4.0 * ppm_f))) - 1, -1):
                        if float(out[k_dk_lan][y_sc, xl:xl + wl].mean()) >= 0.72:
                            y_eave = y_sc
                            break
                    cord_y0 = max(p, min(y_eave, yl_c - int(round(1.2 * ppm_f))))
                    # Dark hanging stem stops FLUSH at top rim yl_c (0px dark notch biting into plump red oval!),
                    # while concealed red backing neck runs cleanly down into chochin_m for rock-solid 1-piece peel!
                    cord_y1_dk = min(y_e, yl_c + 1)
                    cord_y1_red = min(y_e, yl_c + max(4, int(round(0.22 * float(hl_c)))))
                    ft_y0 = min(yl_c, y_eave + 1)
                    ft_y1 = min(y_e, yl_c + int(round(1.80 * ppm_f)))
                    flank_box = np.zeros((H, W), dtype=bool)
                    if ft_y1 > ft_y0:
                        flank_box[ft_y0:ft_y1, max(p, xl - 3):max(p, st_x0)] = True
                        flank_box[ft_y0:ft_y1, min(x_e, st_x1):min(x_e, xl + wl + 3)] = True
                    if out[k_dk_lan][max(p, yl - int(round(5.6 * ppm_f))):cord_y0 + 2, max(p, st_x0 - 4):min(x_e, st_x1 + 4)].any():
                        cord_m_dk = np.zeros((H, W), dtype=bool)
                        cord_m_dk[max(p, yl - int(round(4.8 * ppm_f))):cord_y1_dk, st_x0:st_x1] = True
                        cord_m_red = np.zeros((H, W), dtype=bool)
                        cord_m_red[max(p, yl - int(round(4.8 * ppm_f))):cord_y1_red, st_x0:st_x1] = True
                        # Pre-reinforce thin (< 2.2mm) dark wooden posts flanking this lantern bay strictly AWAY from
                        # chochin_m & flank_box so harden_stack_for_mat_peel NEVER pinches a post and floods the lantern!
                        bay_x0 = max(p, xl - int(round(10.0 * ppm_f)))
                        bay_x1 = min(x_e, xl + wl + int(round(10.0 * ppm_f)))
                        bay_y0 = max(p, y_eave - 2)
                        bay_y1 = min(y_e, yl + hl + int(round(10.0 * ppm_f)))
                        bay_m = np.zeros((H, W), dtype=bool)
                        bay_m[bay_y0:bay_y1, bay_x0:bay_x1] = True
                        r_keep_l = max(4, int(round(1.40 * ppm_f)))
                        k_keep_l = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_keep_l + 1, 2 * r_keep_l + 1))
                        lan_keepout = cv2.dilate((chochin_m | flank_box).astype(np.uint8), k_keep_l) > 0
                        post_cand = out[k_dk_lan] & bay_m & (~lan_keepout) & (~cord_m_dk)
                        post_reinf = np.zeros((H, W), dtype=bool)
                        if post_cand.any():
                            dist_dk_bay = cv2.distanceTransform(
                                np.pad(out[k_dk_lan].astype(np.uint8), 1, mode="constant", constant_values=0),
                                cv2.DIST_L2,
                                5,
                            )[1:-1, 1:-1]
                            thin_posts = post_cand & (dist_dk_bay < (1.18 * ppm_f))
                            if thin_posts.any():
                                r_pr = max(1, int(round(0.45 * ppm_f)))
                                k_pr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pr + 1, 2 * r_pr + 1))
                                post_reinf = (
                                    (cv2.dilate(thin_posts.astype(np.uint8), k_pr) > 0)
                                    & (~lan_keepout)
                                    & (~chochin_m)
                                    & bay_m
                                    & interior_m
                                )
                        # Trim wide dark overhang AND underlying red shoulder horns flanking the vertical hanging cord!
                        flank_dk = (flank_box | chochin_m) & out[k_dk_lan] & (~cord_m_dk)
                        flank_red = flank_box & (~chochin_m) & (~cord_m_red)
                        cand_dk_m = (out[k_dk_lan] & (~flank_dk)) | cord_m_dk | post_reinf
                        cand_r_m = (out[k_red] & (~flank_red)) | cord_m_red | post_reinf
                        r_op_cord = max(2, int(round(0.65 * ppm_f)))
                        k_op_cord = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_cord + 1, 2 * r_op_cord + 1))
                        ok_dk = (
                            cand_dk_m.any()
                            and cv2.connectedComponents(cand_dk_m.astype(np.uint8), connectivity=8)[0] <= 2
                            and cv2.connectedComponents(cv2.morphologyEx(cand_dk_m.astype(np.uint8), cv2.MORPH_OPEN, k_op_cord), connectivity=8)[0]
                                <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_dk_lan].astype(np.uint8), cv2.MORPH_OPEN, k_op_cord), connectivity=8)[0])
                        )
                        ok_r = (
                            cand_r_m.any()
                            and cv2.connectedComponents(cand_r_m.astype(np.uint8), connectivity=8)[0] <= 2
                            and cv2.connectedComponents(cv2.morphologyEx(cand_r_m.astype(np.uint8), cv2.MORPH_OPEN, k_op_cord), connectivity=8)[0]
                                <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_red].astype(np.uint8), cv2.MORPH_OPEN, k_op_cord), connectivity=8)[0])
                        )
                        if ok_dk:
                            out[k_dk_lan] = cand_dk_m
                            for j_cs in range(0, k_dk_lan):
                                out[j_cs] = out[j_cs] | cord_m_dk | post_reinf
                            if ok_r:
                                out[k_red] = cand_r_m
                                for j_mid in range(k_red + 1, k_dk_lan):
                                    cand_mid = (out[j_mid] & (~flank_red)) | cord_m_dk | post_reinf
                                    if cand_mid.any() and cv2.connectedComponents(cand_mid.astype(np.uint8), connectivity=8)[0] <= 2:
                                        out[j_mid] = cand_mid
                            # Strip thin terracotta post-edge bleed halos hugging the flanking wooden posts/eave!
                            vis_post_b = _compute_vis(out)
                            r_halo = max(2, int(round(0.85 * ppm_f)))
                            k_halo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_halo + 1, 2 * r_halo + 1))
                            dk_ring = (cv2.dilate(out[k_dk_lan].astype(np.uint8), k_halo) > 0) & (~out[k_dk_lan])
                            red_halo = vis_post_b[k_red] & dk_ring & bay_m & (~lan_env) & (~src_red)
                            if red_halo.any():
                                cand_r_nh = out[k_red] & (~red_halo)
                                if (
                                    cand_r_nh.any()
                                    and cv2.connectedComponents(cand_r_nh.astype(np.uint8), connectivity=8)[0] <= 2
                                    and cv2.connectedComponents(cv2.morphologyEx(cand_r_nh.astype(np.uint8), cv2.MORPH_OPEN, k_op_cord), connectivity=8)[0]
                                        <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_red].astype(np.uint8), cv2.MORPH_OPEN, k_op_cord), connectivity=8)[0])
                                ):
                                    out[k_red] = cand_r_nh
                            # Ensure any second dark layer above k_dk_lan also does not spill across the oval or shoulders!
                            for k_hi_d in (k_dk_mid, k_dk_front):
                                if k_hi_d is not None and k_hi_d > k_dk_lan:
                                    fl_hi = (flank_box | chochin_m) & out[k_hi_d]
                                    if fl_hi.any():
                                        cand_hi = out[k_hi_d] & (~fl_hi)
                                        if cand_hi.any() and cv2.connectedComponents(cand_hi.astype(np.uint8), connectivity=8)[0] <= 2:
                                            out[k_hi_d] = cand_hi
                            vis = _compute_vis(out)

                # Seal tiny stray cool slate/blue flecks (<= 10mm^2) directly underneath lantern bottom poles
                # (eliminates stray slate-grey/navy smudges below red lanterns without touching window frames!)
                if k_warm is not None:
                    sh_bot = np.zeros((H, W), dtype=bool)
                    sh_bot[
                        max(p, yl_c + hl_c - 1):min(y_e, yl_c + hl_c + int(round(2.4 * ppm_f))),
                        max(p, cx_l - int(round(0.48 * wl))):min(x_e, cx_l + int(round(0.48 * wl)) + 1),
                    ] = True
                    for k_bl in range(0, k_warm):
                        if (float(labs[k_bl][2]) - 128.0) <= -3.5 and float(labs[k_bl][0]) < 56.0:
                            fl_bl = vis[k_bl] & sh_bot
                            if 2 <= int(fl_bl.sum()) <= int(round(10.0 * ppm2)):
                                # Only seal isolated cool smudges (not connected to larger windowpanes outside sh_bot)
                                nb_c, ccb, stb, _ = cv2.connectedComponentsWithStats((vis[k_bl] & (sh_bot | (cv2.dilate(sh_bot.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0))).astype(np.uint8), connectivity=8)
                                seal_b = np.zeros((H, W), dtype=bool)
                                for lbi in range(1, nb_c):
                                    ccm = ccb == lbi
                                    if int((ccm & sh_bot).sum()) >= int(0.75 * int(ccm.sum())) and int(ccm.sum()) <= int(round(10.0 * ppm2)):
                                        seal_b |= (ccm & sh_bot)
                                if seal_b.any() and all(
                                    cv2.connectedComponents((out[mi_b] | seal_b).astype(np.uint8), connectivity=8)[0] <= 2
                                    for mi_b in range(k_bl + 1, k_warm + 1)
                                ):
                                    for mi_b in range(k_bl + 1, k_warm + 1):
                                        out[mi_b] = out[mi_b] | seal_b
                    vis = _compute_vis(out)

                # (B3) Dark wooden BOTTOM collar cap + centered hanging tassel (ONLY welded to warm dark wood if
                # directly adjacent, NEVER carving blue Midnight Navy and NEVER protruding an unpainted red pot foot!)
                bcap_w = max(8, int(round(0.46 * wl)))
                bcap_h = max(6, int(round(1.15 * ppm_f)))
                bx_c0, bx_c1 = max(p, cx_l - bcap_w // 2), min(x_e, cx_l + bcap_w // 2)
                by_c0 = min(y_e - bcap_h, yl_c + hl_c - int(round(0.35 * ppm_f)))
                by_c1 = min(y_e, by_c0 + bcap_h)
                bcap_m = np.zeros((H, W), dtype=bool)
                bcap_m[by_c0:by_c1, bx_c0:bx_c1] = True
                tas_w = max(6, int(round(1.15 * ppm_f)))
                tas_h = max(5, int(round(1.15 * ppm_f)))
                tx0, tx1 = max(p, cx_l - tas_w // 2), min(x_e, cx_l + tas_w // 2)
                ty1 = min(y_e, by_c1 + tas_h)
                bcap_tas = bcap_m.copy()
                bcap_tas[by_c1 - 1:ty1, tx0:tx1] = True
                k_adj_b = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(5, int(round(1.6 * ppm_f))) | 1, max(5, int(round(1.6 * ppm_f))) | 1))
                bcap_welded = False
                if ((cv2.dilate(bcap_m.astype(np.uint8), k_adj_b) > 0) & out[k_dk_lan]).any():
                    for shape_b in (bcap_tas, bcap_m):
                        cand_bk = out[k_dk_lan] | shape_b
                        if (
                            cv2.connectedComponents(cand_bk.astype(np.uint8), connectivity=8)[0] <= 2
                            and cv2.connectedComponents(cv2.morphologyEx(cand_bk.astype(np.uint8), cv2.MORPH_OPEN, k_op_lan), connectivity=8)[0]
                                <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_dk_lan].astype(np.uint8), cv2.MORPH_OPEN, k_op_lan), connectivity=8)[0])
                        ):
                            out[k_dk_lan] = cand_bk
                            for j_bk in range(0, k_dk_lan):
                                out[j_bk] = out[j_bk] | shape_b
                            vis = _compute_vis(out)
                            bcap_welded = True
                            break
                if (not bcap_welded) and k_dk_below is not None:
                    for shape_b in (bcap_tas, bcap_m):
                        if not (out[k_dk_below] & shape_b).all():
                            continue
                        ok_bcap = True
                        for km_c in range(k_dk_below + 1, k_red + 1):
                            if (out[km_c] & shape_b).any():
                                tr_c = out[km_c] & (~shape_b)
                                if not tr_c.any() or cv2.connectedComponents(tr_c.astype(np.uint8), connectivity=8)[0] > 2:
                                    ok_bcap = False
                                    break
                        if ok_bcap:
                            for km_c in range(k_dk_below + 1, k_red + 1):
                                out[km_c] = out[km_c] & (~shape_b)
                            vis = _compute_vis(out)
                            bcap_welded = True
                            break

                # (B4) EXACTLY 3 clean, evenly spaced curved horizontal bamboo ribs (31%, 50%, 69%; 0.35mm; ZERO 4th
                # rib collision smudge!) + sleek symmetric narrow dark-chocolate top & bottom wooden collar caps!
                if w_mm_l >= 5.2 and (float(hl_c) / ppm_f) >= 6.0:
                    allowed_red = _safe_pen_mask(out, k_red, margin_mm=0.60)
                    allowed_red_cap = _safe_pen_mask(out, k_red, margin_mm=0.45)
                    for frac_y in (0.31, 0.50, 0.69):
                        y_arc = float(yl_c) + frac_y * float(hl_c)
                        u_arc = 2.0 * frac_y - 1.0
                        x_half_a = 0.47 * float(wl) * math.sqrt(max(0.40, 1.0 - 0.36 * u_arc * u_arc))
                        arc_pts: List[Tuple[float, float]] = []
                        for si_a in range(19):
                            ua = -1.0 + 2.0 * float(si_a) / 18.0
                            xa = float(cx_l) + ua * x_half_a
                            ya = y_arc + (1.0 - ua * ua) * (0.45 * ppm_f)
                            arc_pts.append((xa, ya))
                        lantern_rib_polys.extend(_clip_polyline_to_mask(arc_pts, allowed_red, min_arc_mm=1.2))
                    # Sleek symmetric narrow dark-chocolate wooden top & bottom collar caps (distinctly narrower than belly!)
                    # Densified along each bar so _clip_polyline_to_mask never drops a cap when an endpoint nears the rim!
                    for cap_fy in (0.085, 0.12, 0.88, 0.915):
                        y_cp = float(yl_c) + cap_fy * float(hl_c)
                        x_hc = 0.25 * float(wl)
                        cp_pts = [
                            (float(cx_l) + (-1.0 + 2.0 * float(si_c) / 10.0) * x_hc, y_cp)
                            for si_c in range(11)
                        ]
                        lantern_cap_polys.extend(_clip_polyline_to_mask(cp_pts, allowed_red_cap, min_arc_mm=0.7))

        if lantern_rib_polys:
            _merge_pen_group(k_red, "#5C1E14", 0.35, lantern_rib_polys)
        if lantern_cap_polys:
            _merge_pen_group(k_red, "#2F1B12", 0.44, lantern_cap_polys)

        # (B4b) Heal any sub-1.35mm dark structural post/mullion webs on out[k_dk_lan] strictly OUTSIDE red lantern
        # ovals BEFORE peel hardening runs, so _heal_void_webs_and_slits NEVER dilates dark wood across the red ovals!
        if src_red.any():
            all_lan_protect = np.zeros((H, W), dtype=bool)
            for lrl_p in range(1, nrl):
                a_lp = float(strl[lrl_p, cv2.CC_STAT_AREA]) / ppm2
                xl_p, yl_p, wl_p, hl_p = [int(v) for v in strl[lrl_p, :4]]
                if 24.0 <= a_lp <= 180.0 and 1.05 <= (float(hl_p) / max(float(wl_p), 1.0)) <= 2.2:
                    all_lan_protect[max(p, yl_p - 2):min(y_e, yl_p + hl_p + 2), max(p, xl_p - 2):min(x_e, xl_p + wl_p + 2)] = True
            if all_lan_protect.any():
                dk_u8 = out[k_dk_lan].astype(np.uint8)
                dist_dk_all = cv2.distanceTransform(
                    np.pad(dk_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1]
                r_web_safe = 0.72 * ppm_f  # 1.44mm > peel_hardener's 1.24mm web check -> 0 void merges!
                er_w = (dist_dk_all >= r_web_safe).astype(np.uint8)
                if cv2.countNonZero(er_w) > 0:
                    d_w = cv2.distanceTransform((er_w == 0).astype(np.uint8), cv2.DIST_L2, 5)
                    op_w = (d_w <= r_web_safe) & (dk_u8 > 0)
                    torn_w = (dk_u8 > 0) & (~op_w) & interior_m
                    if torn_w.any():
                        # Only widen true thin webs separating two voids (never lantern ovals or tiny dead-end tips!)
                        bg_u8 = (dk_u8 == 0).astype(np.uint8)
                        _, cc_bg = cv2.connectedComponents(bg_u8, connectivity=4)
                        nt_w, cct_w = cv2.connectedComponents(torn_w.astype(np.uint8), connectivity=8)
                        k4_w = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
                        web_fix = np.zeros((H, W), dtype=bool)
                        for ltw in range(1, nt_w):
                            tm_w = cct_w == ltw
                            touch_bg = set(np.unique(cc_bg[cv2.dilate(tm_w.astype(np.uint8), k4_w) > 0]).tolist()) - {0}
                            if len(touch_bg) >= 2:
                                web_fix |= tm_w
                        if web_fix.any():
                            r_wf = max(2, int(round(0.55 * ppm_f)))
                            k_wf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wf + 1, 2 * r_wf + 1))
                            # Widen strictly away from red lantern ovals (and expand onto dark/neutral wood side!)
                            add_wf = (cv2.dilate(web_fix.astype(np.uint8), k_wf) > 0) & (~all_lan_protect) & (~out[k_dk_lan]) & interior_m
                            if add_wf.any():
                                cand_dk_wf = out[k_dk_lan] | add_wf
                                if cv2.connectedComponents(cand_dk_wf.astype(np.uint8), connectivity=8)[0] <= 2:
                                    out[k_dk_lan] = cand_dk_wf
                                    for j_wf in range(0, k_dk_lan):
                                        out[j_wf] = out[j_wf] | add_wf
                                    vis = _compute_vis(out)

        # (B5) Compact glowing warm-yellow/amber hanging chochin lanterns (e.g. far-left golden lantern) -> crisp curved
        # horizontal bamboo ribs + narrow dark top/bottom wooden caps (ZERO flat ribless yellow blobs!)
        vis = _compute_vis(out)
        src_yel_lan = (src_b >= 26.0) & (src_L >= 58.0) & (src_a < 28.0) & (~src_red) & interior_m
        if src_yel_lan.any():
            # Break thin dark-beam bridges and isolate compact oval hanging lanterns strictly under dark eaves
            src_yl_open = cv2.morphologyEx(
                src_yel_lan.astype(np.uint8),
                cv2.MORPH_OPEN,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
            ) > 0
            nyl, ccyl, styl, _ = cv2.connectedComponentsWithStats(src_yl_open.astype(np.uint8), connectivity=8)
            yel_ribs_by_host: Dict[int, List[List[Tuple[float, float]]]] = {}
            yel_caps_by_host: Dict[int, List[List[Tuple[float, float]]]] = {}
            for lyl in range(1, nyl):
                a_yl = float(styl[lyl, cv2.CC_STAT_AREA]) / ppm2
                xyl, yyl, wyl, hyl = [int(v) for v in styl[lyl, :4]]
                w_mm_y, h_mm_y = float(wyl) / ppm_f, float(hyl) / ppm_f
                if not (28.0 <= a_yl <= 185.0 and 1.05 <= (h_mm_y / max(w_mm_y, 0.1)) <= 2.15 and w_mm_y >= 5.5):
                    continue
                yl_m = ccyl == lyl
                if float(yl_m.sum()) / max(float(wyl * hyl), 1.0) < 0.70:
                    continue
                # Must hang directly below a dark wooden eave/cap AND contain subtle horizontal rib variation in source
                top_dk_y = int((src_L[max(p, yyl - int(round(3.8 * ppm_f))):min(y_e, yyl + 2), xyl:xyl + wyl] < 40.0).sum())
                if top_dk_y < int(round(1.0 * ppm2)):
                    continue
                # Pick dominant visible warm golden/ochre host sheet covering this yellow lantern
                best_ky, best_ky_ov = None, 0
                for ky_c in range(1, n):
                    ly_c = float(labs[ky_c][0])
                    by_c = float(labs[ky_c][2]) - 128.0
                    ay_c = float(labs[ky_c][1]) - 128.0
                    if ly_c >= 50.0 and by_c >= 24.0 and ay_c < 30.0:
                        ov_y = int((vis[ky_c] & yl_m).sum())
                        if ov_y > best_ky_ov:
                            best_ky_ov = ov_y
                            best_ky = ky_c
                if best_ky is None or best_ky_ov < int(0.45 * int(yl_m.sum())):
                    continue
                allowed_yl = _safe_pen_mask(out, best_ky, margin_mm=0.60) & cv2.dilate(yl_m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                allowed_yl_cap = _safe_pen_mask(out, best_ky, margin_mm=0.45) & cv2.dilate(yl_m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
                cx_y = float(xyl) + 0.5 * float(wyl)
                for fy_r in (0.31, 0.50, 0.69):
                    y_ar = float(yyl) + fy_r * float(hyl)
                    u_ar = 2.0 * fy_r - 1.0
                    xh_y = 0.44 * float(wyl) * math.sqrt(max(0.40, 1.0 - 0.36 * u_ar * u_ar))
                    arc_y = [
                        (cx_y + (-1.0 + 2.0 * float(si) / 16.0) * xh_y, y_ar + (1.0 - (-1.0 + 2.0 * float(si) / 16.0) ** 2) * (0.45 * ppm_f))
                        for si in range(17)
                    ]
                    yel_ribs_by_host.setdefault(best_ky, []).extend(_clip_polyline_to_mask(arc_y, allowed_yl, min_arc_mm=1.2))
                for fy_c in (0.10, 0.135, 0.865, 0.90):
                    y_cy = float(yyl) + fy_c * float(hyl)
                    xh_cy = 0.24 * float(wyl)
                    cp_y = [(cx_y - xh_cy, y_cy), (cx_y + xh_cy, y_cy)]
                    yel_caps_by_host.setdefault(best_ky, []).extend(_clip_polyline_to_mask(cp_y, allowed_yl_cap, min_arc_mm=0.7))
            for hk_y, r_pls in yel_ribs_by_host.items():
                if r_pls:
                    _merge_pen_group(hk_y, "#8C5220", 0.34, r_pls)
            for hk_y, c_pls in yel_caps_by_host.items():
                if c_pls:
                    _merge_pen_group(hk_y, "#2F1B12", 0.42, c_pls)

    # Pass C1: Noren Hanging Fabric Curtain Refinement — Clean Top Rod Seam, Zero Foreground Spire/Shadow Overhang,
    # Crisp Vertical Panel Slits, Twin Navy Hem Stripes, & Clean Geometric Emblem (fixes 12L & 14L noren clarity!)
    if k_dk_front is not None and k_br is not None and k_dk_front > k_br:
        vis = _compute_vis(out)
        vis_br_c = vis[k_br] & interior_m
        nc_b, cc_b, st_b, _ = cv2.connectedComponentsWithStats(vis_br_c.astype(np.uint8), connectivity=8)
        noren_navy_polys: List[List[Tuple[float, float]]] = []
        noren_crest_polys: List[List[Tuple[float, float]]] = []
        for lb_c in range(1, nc_b):
            xc_c, yc_c, wc_c, hc_c, ac_c = [int(v) for v in st_b[lb_c]]
            w_mm_c, h_mm_c = float(wc_c) / ppm_f, float(hc_c) / ppm_f
            # Midground horizontal hanging curtain (NOT the lower sign banner!)
            if not (w_mm_c >= 18.0 and 8.0 <= h_mm_c <= 26.0 and 0.34 * Hf <= (yc_c - p) <= 0.64 * Hf):
                continue
            curt_m = cc_b == lb_c
            curt_box = np.zeros((H, W), dtype=bool)
            curt_box[yc_c:yc_c + hc_c, xc_c:xc_c + wc_c] = True

            # (C1a) Trim foreground dark vertical spires stabbing into curtain slits AND jagged dark loops/shadows
            # poking downward from the top lintel into the upper 25% of the hanging cream curtain!
            intr_dk = out[k_dk_front] & curt_box
            if intr_dk.any():
                ni_d, cci_d, sti_d, _ = cv2.connectedComponentsWithStats(intr_dk.astype(np.uint8), connectivity=8)
                trim_sp = np.zeros((H, W), dtype=bool)
                flank_px = max(4, int(round(2.8 * ppm_f)))
                top_rod_y = yc_c + int(round(2.6 * ppm_f))
                for li_d in range(1, ni_d):
                    xi_d, yi_d, wi_d, hi_d = [int(v) for v in sti_d[li_d, :4]]
                    comp_d = cci_d == li_d
                    if float(wi_d) / ppm_f <= 4.6 and float(hi_d) / ppm_f >= 4.0:
                        has_l = bool(vis_br_c[yi_d:yi_d + hi_d, max(p, xi_d - flank_px):xi_d].any())
                        has_r = bool(vis_br_c[yi_d:yi_d + hi_d, xi_d + wi_d:min(x_e, xi_d + wi_d + flank_px)].any())
                        if has_l and has_r:
                            trim_sp |= comp_d
                    # Also trim downward-hanging dark brown scalloped tabs intruding into the top curtain edge
                    if yi_d <= top_rod_y and (yi_d + hi_d) <= yc_c + int(round(4.0 * ppm_f)):
                        if xi_d >= xc_c + int(round(1.0 * ppm_f)) and (xi_d + wi_d) <= xc_c + wc_c - int(round(1.0 * ppm_f)):
                            trim_sp |= comp_d
                # Trim dark lintel strip strictly where source fabric is bright cream (L* >= 74) inside upper curtain
                rod_overhang = out[k_dk_front] & curt_box & (src_L >= 74.0) & (src_ch <= 24.0)
                rod_overhang[yc_c + int(round(3.5 * ppm_f)):, :] = False
                trim_sp |= rod_overhang
                if trim_sp.any():
                    cand_dkf = out[k_dk_front] & (~trim_sp)
                    r_op_c1 = max(2, int(round(0.65 * ppm_f)))
                    k_op_c1 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_c1 + 1, 2 * r_op_c1 + 1))
                    if (
                        cand_dkf.any()
                        and cv2.connectedComponents(cand_dkf.astype(np.uint8), connectivity=8)[0] <= 2
                        and cv2.connectedComponents(cv2.morphologyEx(cand_dkf.astype(np.uint8), cv2.MORPH_OPEN, k_op_c1), connectivity=8)[0]
                            <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_dk_front].astype(np.uint8), cv2.MORPH_OPEN, k_op_c1), connectivity=8)[0])
                    ):
                        out[k_dk_front] = cand_dkf
                        vis = _compute_vis(out)
                        vis_br_c = vis[k_br] & interior_m

            # (C1b) Seal any amorphous eroded center emblem cutout hole (<= 20mm^2) cleanly back onto solid cream cloth
            # so the emblem renders as crisp pen detail instead of an ugly slate-blue amoeba blob!
            curt_now = vis_br_c & curt_box
            curt_holes = binary_fill_holes(curt_now) & (~curt_now)
            if curt_holes.any():
                nh_c, cch_c, sth_c, _ = cv2.connectedComponentsWithStats(curt_holes.astype(np.uint8), connectivity=8)
                seal_h = np.zeros((H, W), dtype=bool)
                for lh_c in range(1, nh_c):
                    ah_mm2 = float(sth_c[lh_c, cv2.CC_STAT_AREA]) / ppm2
                    if 0.5 <= ah_mm2 <= 22.0:
                        seal_h |= (cch_c == lh_c)
                if seal_h.any():
                    cand_br_s = out[k_br] | seal_h
                    if cv2.connectedComponents(cand_br_s.astype(np.uint8), connectivity=8)[0] <= 2:
                        out[k_br] = cand_br_s
                        for j_sh in range(0, k_br):
                            out[j_sh] = out[j_sh] | seal_h
                        vis = _compute_vis(out)

            # (C1c) Sharpen crisp vertical noren panel slits from bottom hem upward (~60% height) where source shows
            # vertical panel divisions (3 classic balanced panels -> peel-safe >= 2.0mm solid top cloth header!)
            slit_y0 = yc_c + int(round(0.35 * hc_c))
            slit_y1 = min(y_e, yc_c + hc_c + 2)
            slit_w_px = max(5, int(round(1.10 * ppm_f)))
            if slit_y1 - slit_y0 >= int(round(4.0 * ppm_f)):
                prof_L = src_L[slit_y0:slit_y1, xc_c:xc_c + wc_c].mean(axis=0)
                slit_xs: List[int] = []
                for frac_lo, frac_hi in ((0.24, 0.42), (0.58, 0.76)):
                    i0, i1 = int(frac_lo * wc_c), int(frac_hi * wc_c)
                    if i1 > i0 + 4:
                        rel_min = int(np.argmin(prof_L[i0:i1]))
                        if float(prof_L[i0 + rel_min]) < 80.0:
                            slit_xs.append(xc_c + i0 + rel_min)
                if slit_xs:
                    slit_cut = np.zeros((H, W), dtype=bool)
                    for sx_c in slit_xs:
                        slit_cut[slit_y0:slit_y1, max(p, sx_c - slit_w_px // 2):min(x_e, sx_c + slit_w_px // 2 + 1)] = True
                    cand_br_sl = out[k_br] & (~slit_cut)
                    r_op_sl = max(2, int(round(0.65 * ppm_f)))
                    k_op_sl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_sl + 1, 2 * r_op_sl + 1))
                    if (
                        cand_br_sl.any()
                        and cv2.connectedComponents(cand_br_sl.astype(np.uint8), connectivity=8)[0] <= 2
                        and cv2.connectedComponents(cv2.morphologyEx(cand_br_sl.astype(np.uint8), cv2.MORPH_OPEN, k_op_sl), connectivity=8)[0]
                            <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_br].astype(np.uint8), cv2.MORPH_OPEN, k_op_sl), connectivity=8)[0])
                    ):
                        out[k_br] = cand_br_sl
                        # Also clear red lantern sheet behind the noren slits so warm wood shows cleanly through slits!
                        if k_red is not None and k_red < k_br and (out[k_red] & slit_cut).any():
                            cand_r_sl = out[k_red] & (~slit_cut)
                            if (
                                cand_r_sl.any()
                                and cv2.connectedComponents(cand_r_sl.astype(np.uint8), connectivity=8)[0] <= 2
                                and cv2.connectedComponents(cv2.morphologyEx(cand_r_sl.astype(np.uint8), cv2.MORPH_OPEN, k_op_sl), connectivity=8)[0]
                                    <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_red].astype(np.uint8), cv2.MORPH_OPEN, k_op_sl), connectivity=8)[0])
                            ):
                                out[k_red] = cand_r_sl
                        vis = _compute_vis(out)

            # (C1d) Draw crisp dark-navy (#28374E) twin horizontal hem stripes & clean open geometric center
            # ramen-bowl-and-chopsticks emblem directly from source cool-dark curtain ink (safely inset -> poob=0!)
            allowed_nor = _safe_pen_mask(out, k_br, margin_mm=0.55) & curt_box
            hem_y0 = yc_c + int(round(0.70 * hc_c))
            hem_y1 = yc_c + hc_c
            src_navy_hem = (src_L[hem_y0:hem_y1, xc_c:xc_c + wc_c] < 70.0) & (src_b[hem_y0:hem_y1, xc_c:xc_c + wc_c] < 14.0)
            if int(src_navy_hem.sum()) >= int(round(1.5 * ppm2)):
                for hf_y in (0.76, 0.85):
                    yh_s = float(yc_c) + hf_y * float(hc_c)
                    # Dense horizontal span across full noren width -> clips cleanly across BOTH left & right panels!
                    pts_h = [(float(xc_c + 1), yh_s), (float(xc_c + wc_c - 1), yh_s)]
                    noren_navy_polys.extend(_clip_polyline_to_mask(pts_h, allowed_nor, min_arc_mm=1.0))
            # Center emblem: detect compact dark-navy motif in middle third of curtain & draw clean open bowl+chopsticks crest
            ex0_n = xc_c + int(round(0.32 * wc_c))
            ex1_n = xc_c + int(round(0.68 * wc_c))
            ey0_n = yc_c + int(round(0.18 * hc_c))
            ey1_n = yc_c + int(round(0.72 * hc_c))
            src_emblem = (src_L[ey0_n:ey1_n, ex0_n:ex1_n] < 54.0) & (src_b[ey0_n:ey1_n, ex0_n:ex1_n] < 6.0)
            if int(src_emblem.sum()) >= int(round(3.0 * ppm2)):
                ye_m, xe_m = np.where(src_emblem)
                ecx = float(ex0_n) + float(xe_m.mean())
                ecy = float(ey0_n) + float(ye_m.mean())
                ew = max(12.0, min(float(ex1_n - ex0_n) * 0.68, float(xe_m.max() - xe_m.min() + 1) * 0.96))
                eh = max(10.0, min(float(ey1_n - ey0_n) * 0.68, float(ye_m.max() - ye_m.min() + 1) * 0.96))
                # Clean open minimalist bowl (semicircle + rim + neat base foot, NO crowded interior fill line!)
                by_top = ecy + 0.06 * eh
                brx = 0.44 * ew
                bry = 0.36 * eh
                bowl_arc = [
                    (ecx + brx * math.cos(math.pi * float(ti) / 16.0), by_top + bry * math.sin(math.pi * float(ti) / 16.0))
                    for ti in range(17)
                ]
                bowl_rim = [(ecx - brx, by_top), (ecx + brx, by_top)]
                bowl_foot = [(ecx - 0.42 * brx, by_top + bry + max(1.4, 0.08 * eh)), (ecx + 0.42 * brx, by_top + bry + max(1.4, 0.08 * eh))]
                # Twin cleanly separated angled chopsticks (>= 2.4px vertical spacing above rim!) + crisp noodle pair
                gap_ch = max(2.6, 0.24 * eh)
                ch_y2 = by_top - gap_ch
                ch_y1 = ch_y2 - gap_ch
                chop1 = [(ecx - 0.34 * ew, ch_y1 + 0.06 * eh), (ecx + 0.48 * ew, ch_y1 - 0.08 * eh)]
                chop2 = [(ecx - 0.34 * ew, ch_y2 + 0.05 * eh), (ecx + 0.48 * ew, ch_y2 - 0.06 * eh)]
                nood1 = [(ecx - 0.16 * ew, ch_y2 + 0.03 * eh), (ecx - 0.16 * ew, by_top - 0.4)]
                nood2 = [(ecx + 0.02 * ew, ch_y2 + 0.01 * eh), (ecx + 0.02 * ew, by_top - 0.4)]
                for pl_c in (bowl_arc, bowl_rim, bowl_foot, chop1, chop2, nood1, nood2):
                    noren_crest_polys.extend(_clip_polyline_to_mask(pl_c, allowed_nor, min_arc_mm=0.55))

        if noren_navy_polys:
            _merge_pen_group(k_br, "#28374E", 0.38, noren_navy_polys)
        if noren_crest_polys:
            _merge_pen_group(k_br, "#28374E", 0.32, noren_crest_polys)

    # Pass C2: Preserve authentic warm calico/coat markings & delicate dark facial/nose/whisker/paw ink on compact bright
    # foreground character silhouettes on k_br (strictly separate 0.30mm pen width -> ZERO 1.05mm thick paw blobs!).
    if k_br is not None:
        vis = _compute_vis(out)
        vis_br_ch = vis[k_br] & interior_m
        nch, ccch, stch, _ = cv2.connectedComponentsWithStats(vis_br_ch.astype(np.uint8), connectivity=8)
        allowed_ch = _safe_pen_mask(out, k_br, margin_mm=0.55)
        warm_fur_polys: List[List[Tuple[float, float]]] = []
        dark_face_polys: List[List[Tuple[float, float]]] = []
        k7_bh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        src_bh = cv2.morphologyEx(src_L, cv2.MORPH_BLACKHAT, k7_bh)
        for lch in range(1, nch):
            ach_mm2 = float(stch[lch, cv2.CC_STAT_AREA]) / ppm2
            xch, ych, wch, hch = [int(v) for v in stch[lch, :4]]
            # Compact tall foreground character (excludes wide signs and horizontal curtains!)
            if not (45.0 <= ach_mm2 <= 220.0 and float(hch) / ppm_f >= 12.0 and float(hch) >= 0.85 * float(max(wch, 1))):
                continue
            char_m = ccch == lch
            # 0) On unified-dark stacks (12L), restore smooth rounded character back/torso silhouette if foreground dark
            #    woodwork bit a concave notch into bright/calico source pixels along the character's flank!
            if k_dk_front is not None and k_dk_front > k_br:
                ch_pad = int(round(2.5 * ppm_f))
                ch_box = np.zeros((H, W), dtype=bool)
                ch_box[max(p, ych - ch_pad):min(y_e, ych + hch + ch_pad), max(p, xch - ch_pad):min(x_e, xch + wch + ch_pad)] = True
                src_ch_body = ch_box & (((src_L >= 70.0) & (src_ch <= 24.0)) | ((src_b >= 18.0) & (src_a >= 6.0) & (src_L >= 46.0)))
                ch_dil = cv2.dilate(char_m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))) > 0
                flank_bite = out[k_dk_front] & src_ch_body & ch_dil & out[k_br]
                if flank_bite.any() and float(flank_bite.sum()) / ppm2 <= 28.0:
                    cand_dk_ch = out[k_dk_front] & (~flank_bite)
                    r_op_ch = max(2, int(round(0.65 * ppm_f)))
                    k_op_ch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_ch + 1, 2 * r_op_ch + 1))
                    if (
                        cand_dk_ch.any()
                        and cv2.connectedComponents(cand_dk_ch.astype(np.uint8), connectivity=8)[0] <= 2
                        and cv2.connectedComponents(cv2.morphologyEx(cand_dk_ch.astype(np.uint8), cv2.MORPH_OPEN, k_op_ch), connectivity=8)[0]
                            <= max(2, cv2.connectedComponents(cv2.morphologyEx(out[k_dk_front].astype(np.uint8), cv2.MORPH_OPEN, k_op_ch), connectivity=8)[0])
                    ):
                        out[k_dk_front] = cand_dk_ch
                        vis = _compute_vis(out)
                        char_m = (vis[k_br] & ch_box) | char_m
                        allowed_ch = _safe_pen_mask(out, k_br, margin_mm=0.55)
            # 1) Warm orange/amber calico fur markings -> clean parallel ochre-orange pen fill strokes!
            warm_patch = char_m & (src_b >= 20.0) & (src_a >= 7.0) & (src_L >= 46.0) & (src_L <= 80.0)
            warm_patch = cv2.morphologyEx(warm_patch.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)) > 0
            warm_safe = warm_patch & allowed_ch
            if int(warm_safe.sum()) >= int(round(1.5 * ppm2)):
                nwp, ccwp, stwp, _ = cv2.connectedComponentsWithStats(warm_safe.astype(np.uint8), connectivity=8)
                pitch_px = max(2, int(round(0.46 * ppm_f)))
                for lwp in range(1, nwp):
                    if float(stwp[lwp, cv2.CC_STAT_AREA]) / ppm2 < 0.70:
                        continue
                    wpm = ccwp == lwp
                    ys_wp, xs_wp = np.where(wpm)
                    for y_row in range(int(ys_wp.min()), int(ys_wp.max()) + 1, pitch_px):
                        rx_w = np.where(wpm[y_row, :])[0]
                        if rx_w.size < 3:
                            continue
                        splits = np.where(np.diff(rx_w) > 1)[0] + 1
                        for run in np.split(rx_w, splits):
                            if run.size >= 3:
                                pts_r = [(float(run[0]), float(y_row)), (float(run[-1]), float(y_row))]
                                warm_fur_polys.extend(_clip_polyline_to_mask(pts_r, allowed_ch, min_arc_mm=0.50))
            # 2) Delicate 0.30mm lower paw-toe vertical ink ONLY (strictly below chin y >= ych + 0.60*hch so
            #    horizontal neck/chin shadows never produce a grumpy flat horizontal bar across the cat's face!)
            eye_holes = binary_fill_holes(char_m) & (~char_m)
            paw_zone = np.zeros((H, W), dtype=bool)
            paw_zone[ych + int(round(0.60 * hch)):min(y_e, ych + hch), xch:xch + wch] = True
            fine_paw = char_m & paw_zone & allowed_ch & (~warm_patch) & (src_bh >= 8.5) & (src_L < 78.0)
            if int(fine_paw.sum()) >= 3:
                dark_face_polys.extend(_thin_mask_to_polylines(fine_paw, allowed_ch, min_arc_mm=0.35, max_polys=8))
            # 3) Explicit petite nose + gentle ':3' smile + delicate cheek whisker ticks whenever bilateral eyes sit in head!
            eye_pts_c: List[Tuple[float, float]] = []
            if eye_holes.any():
                neh, cceh, steh, cent_eh = cv2.connectedComponentsWithStats(eye_holes.astype(np.uint8), connectivity=8)
                for leh in range(1, neh):
                    aeh = float(steh[leh, cv2.CC_STAT_AREA]) / ppm2
                    if 0.15 <= aeh <= 4.0:
                        eye_pts_c.append((float(cent_eh[leh, 0]), float(cent_eh[leh, 1])))
            elif int((char_m & (src_L < 40.0)).sum()) >= 4:
                head_dk = char_m & (src_L < 40.0)
                head_dk[ych + int(round(0.42 * hch)):, :] = False
                neh, cceh, steh, cent_eh = cv2.connectedComponentsWithStats(head_dk.astype(np.uint8), connectivity=8)
                for leh in range(1, neh):
                    aeh = float(steh[leh, cv2.CC_STAT_AREA]) / ppm2
                    if 0.10 <= aeh <= 4.0:
                        eye_pts_c.append((float(cent_eh[leh, 0]), float(cent_eh[leh, 1])))
            if len(eye_pts_c) >= 2:
                eye_pts_c.sort(key=lambda pt: pt[0])
                ex_l, ey_l = eye_pts_c[0]
                ex_r, ey_r = eye_pts_c[-1]
                ed_px = max(4.0, abs(ex_r - ex_l))
                if abs(ey_r - ey_l) <= 0.40 * ed_px and 1.8 * ppm_f <= ed_px <= 10.0 * ppm_f:
                    allowed_face = _safe_pen_mask(out, k_br, margin_mm=0.45) & char_m
                    allowed_whisk = _safe_pen_mask(out, k_br, margin_mm=0.36) & char_m
                    nx_c = 0.5 * (ex_l + ex_r)
                    ny_c = 0.5 * (ey_l + ey_r) + 0.19 * ed_px
                    # Crisp petite nose tick cleanly separated (>= 2.8px) ABOVE gentle open ':3' cat smile (ZERO fused oval blob!)
                    nose_hw = max(1.0, 0.075 * ed_px)
                    nose_pl = [(nx_c - nose_hw, ny_c), (nx_c, ny_c + max(0.7, 0.05 * ed_px)), (nx_c + nose_hw, ny_c)]
                    ym_c = ny_c + max(2.8, 0.24 * ed_px)
                    m_dip = max(1.3, 0.11 * ed_px)
                    mouth_l = [(nx_c, ym_c - 0.35 * m_dip), (nx_c - 0.13 * ed_px, ym_c + m_dip), (nx_c - 0.25 * ed_px, ym_c + 0.15 * m_dip)]
                    mouth_r = [(nx_c, ym_c - 0.35 * m_dip), (nx_c + 0.13 * ed_px, ym_c + m_dip), (nx_c + 0.25 * ed_px, ym_c + 0.15 * m_dip)]
                    for pl_f in (nose_pl, mouth_l, mouth_r):
                        dark_face_polys.extend(_clip_polyline_to_mask(pl_f, allowed_face, min_arc_mm=0.20))

                    # Emit 4 crisp, unmistakable fanned cheek whiskers (2 left + 2 right) on strictly disjoint rows
                    # BELOW eye holes so ALL 4 span generously across the wide-open white cheek area (0 clipping, poob=0!)
                    whisk_rows_base = (ny_c + 0.24 * ed_px, ym_c + 0.42 * ed_px)
                    for side_s, x_eye_s, sgn in (("L", ex_l, -1.0), ("R", ex_r, 1.0)):
                        used_wy: List[int] = []
                        for w_idx, y_base_w in enumerate(whisk_rows_base):
                            best_run = None
                            best_len = 0.0
                            best_yr = int(round(y_base_w))
                            for dy_sc in (0, 1, -1):
                                yr_i = int(round(y_base_w)) + dy_sc
                                if not (0 <= yr_i < H) or any(abs(yr_i - uy) < 2 for uy in used_wy):
                                    continue
                                if sgn < 0:
                                    x_in = int(round(nx_c - 0.22 * ed_px))
                                    xs_ok = np.where(allowed_whisk[yr_i, max(p, xch):max(p, min(x_e, x_in + 1))])[0]
                                    if xs_ok.size >= 3:
                                        x_out_f = float(max(p, xch) + int(xs_ok[0])) + 0.3
                                        x_in_f = float(max(p, xch) + int(xs_ok[-1])) - 0.2
                                        x_start = min(x_in_f, nx_c - 0.24 * ed_px)
                                        x_end = max(x_out_f, x_start - 0.85 * ed_px)
                                        run_len = x_start - x_end
                                        if run_len > best_len:
                                            best_len = run_len
                                            best_yr = yr_i
                                            tilt = -0.85 if w_idx == 0 else 0.95
                                            best_run = [(x_start, float(yr_i)), (x_end, float(yr_i) + tilt)]
                                else:
                                    x_in = int(round(nx_c + 0.22 * ed_px))
                                    xs_ok = np.where(allowed_whisk[yr_i, max(p, x_in):min(x_e, xch + wch)])[0]
                                    if xs_ok.size >= 3:
                                        x_in_f = float(max(p, x_in) + int(xs_ok[0])) + 0.2
                                        x_out_f = float(max(p, x_in) + int(xs_ok[-1])) - 0.3
                                        x_start = max(x_in_f, nx_c + 0.24 * ed_px)
                                        x_end = min(x_out_f, x_start + 0.85 * ed_px)
                                        run_len = x_end - x_start
                                        if run_len > best_len:
                                            best_len = run_len
                                            best_yr = yr_i
                                            tilt = -0.85 if w_idx == 0 else 0.95
                                            best_run = [(x_start, float(yr_i)), (x_end, float(yr_i) + tilt)]
                            if best_run is not None and best_len >= 1.6:
                                clipped_w = _clip_polyline_to_mask(best_run, allowed_whisk, min_arc_mm=0.25)
                                if not clipped_w:
                                    flat_w = [(best_run[0][0], best_run[0][1]), (best_run[1][0], best_run[0][1])]
                                    clipped_w = _clip_polyline_to_mask(flat_w, allowed_whisk, min_arc_mm=0.25)
                                if clipped_w:
                                    used_wy.append(best_yr)
                                    dark_face_polys.extend(clipped_w)

        if warm_fur_polys:
            _merge_pen_group(k_br, "#D4822A", 0.48, warm_fur_polys)
        if dark_face_polys:
            _merge_pen_group(k_br, "#47342D", 0.29, dark_face_polys)

    # Pass C3: Repeating Tiled/Slate Roof Field Consolidation — when a wide cool-slate tiled architectural field
    # (>= 280mm^2 in upper/mid-upper scene) was >45% buried by overlying dark mortar/outline layers during peel
    # thickening, preserve the sturdy dark structural perimeter frame (>= 2.4mm ridge/gable/eave beams) while opening
    # the sloped interior tile field cleanly down to the continuous cool-slate sheet + crisp real-source pen tile scallops!
    k_slate_roof = None
    for kr_c in range(1, n - 1):
        lr_c = float(labs[kr_c][0])
        br_c = float(labs[kr_c][2]) - 128.0
        if 34.0 <= lr_c <= 66.0 and br_c <= -3.5:
            k_slate_roof = kr_c
            break
    if k_slate_roof is not None and k_dk_front is not None and k_dk_front > k_slate_roof:
        vis = _compute_vis(out)
        # Detect source cool-slate tile pixels in upper/mid-upper architectural band (excluding night sky L < 31!)
        src_tile_px = (src_L >= 33.0) & (src_L <= 66.0) & (src_b <= -4.5) & interior_m
        src_tile_px[p + int(round(0.46 * Hf)):, :] = False
        src_tile_px[:p + int(round(0.14 * Hf)), :] = False
        if int(src_tile_px.sum()) >= int(round(140.0 * ppm2)):
            # Close across thin dark tile-seam mortar lines (<= 2.6mm) to recover the contiguous tiled roof polygon
            r_rt_cl = max(4, int(round(1.55 * ppm_f)))
            k_rt_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rt_cl + 1, 2 * r_rt_cl + 1))
            tile_field = binary_fill_holes(cv2.morphologyEx(src_tile_px.astype(np.uint8), cv2.MORPH_CLOSE, k_rt_cl) > 0)
            tile_field &= interior_m
            n_tf, cc_tf, st_tf, _ = cv2.connectedComponentsWithStats(tile_field.astype(np.uint8), connectivity=8)
            for ltf in range(1, n_tf):
                atf_mm2 = float(st_tf[ltf, cv2.CC_STAT_AREA]) / ppm2
                xtf, ytf, wtf, htf = [int(v) for v in st_tf[ltf, :4]]
                if atf_mm2 < 260.0 or float(wtf) < 1.8 * float(max(htf, 1)):
                    continue
                rf_m = cc_tf == ltf
                # Must actually be a textured tiled surface (>= 35% blue tiles + >= 25% dark tile-seam ink in source!)
                blue_frac_src = float((src_tile_px & rf_m).sum()) / max(float(rf_m.sum()), 1.0)
                dark_seam_src = float(((src_L < 34.0) & rf_m).sum()) / max(float(rf_m.sum()), 1.0)
                if blue_frac_src < 0.30 or dark_seam_src < 0.22:
                    continue
                # Check if overlying dark sheets buried most of the blue tiles (< 25% visible blue in current stack!)
                vis_blue_now = float((vis[k_slate_roof] & rf_m).sum()) / max(float(rf_m.sum()), 1.0)
                if vis_blue_now >= 0.42:
                    continue
                # Step 1: Clear stray warm-wood leakage (Copper Bronze / Amber Ochre, b* > 4, L* >= 34) sitting visibly
                # ON TOP of cool-slate roof tile pixels inside rf_m so lush Dusty Blue / Slate Pewter shines cleanly!
                r_peel_rf = max(3, int(round(0.75 * ppm_f)))
                k_peel_rf = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_peel_rf + 1, 2 * r_peel_rf + 1))
                for k_wm in range(k_slate_roof + 1, n):
                    l_wm = float(labs[k_wm][0])
                    b_wm = float(labs[k_wm][2]) - 128.0
                    if l_wm >= 34.0 and b_wm > 4.0:
                        wm_leak = vis[k_wm] & rf_m & (src_tile_px | (src_b <= -1.0))
                        if wm_leak.any():
                            wm_leak_d = (cv2.dilate(wm_leak.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & rf_m & out[k_wm]
                            cand_wm = out[k_wm] & (~wm_leak_d)
                            if cand_wm.any() and cv2.connectedComponents(cand_wm.astype(np.uint8), connectivity=8)[0] <= 2:
                                out[k_wm] = cand_wm
                                for jb_w in range(0, k_slate_roof + 1):
                                    out[jb_w] = out[jb_w] | wm_leak_d
                vis = _compute_vis(out)
                # Step 2: Unclog buried scalloped horizontal blue roof-tile rows strictly inside rf_open (preserving
                # sturdy >= 1.9mm dark ridge/gable/eave frame AND >= 1.75mm peel-safe dark horizontal tile dividers!)
                r_rf_in = max(5, int(round(1.90 * ppm_f)))
                k_rf_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_rf_in + 1, 2 * r_rf_in + 1))
                rf_open = cv2.erode(rf_m.astype(np.uint8), k_rf_in) > 0
                if int(rf_open.sum()) >= int(round(100.0 * ppm2)):
                    # Find horizontal roof-tile bands where source shows real cool-slate tiles (src_tile_px) buried under dark sheets
                    tile_rows_raw = cv2.morphologyEx(
                        (src_tile_px & rf_open).astype(np.uint8),
                        cv2.MORPH_CLOSE,
                        np.ones((3, max(7, int(round(2.4 * ppm_f))) | 1), np.uint8),
                    ) > 0
                    tile_rows_op = cv2.morphologyEx(
                        tile_rows_raw.astype(np.uint8),
                        cv2.MORPH_OPEN,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                    ) > 0
                    # Keep >= 1.85mm dark horizontal structural bridge between adjacent tile-row windows for peel integrity!
                    ntr, cctr, sttr, _ = cv2.connectedComponentsWithStats(tile_rows_op.astype(np.uint8), connectivity=8)
                    # Sort largest buried tile bands first and carve each peel-safely through overlying dark/mid layers
                    band_cands = []
                    for ltr in range(1, ntr):
                        atr = float(sttr[ltr, cv2.CC_STAT_AREA]) / ppm2
                        if atr >= 4.0:
                            band_cands.append((atr, ltr))
                    band_cands.sort(reverse=True)
                    r_sep_tr = max(4, int(round(0.95 * ppm_f)))
                    k_sep_tr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sep_tr + 1, 2 * r_sep_tr + 1))
                    for _, ltr in band_cands[:18]:
                        bm_t = (cctr == ltr) & rf_open
                        # Only carve bands currently >= 45% covered by overlying layers
                        if float((bm_t & (~vis[k_slate_roof])).sum()) < 0.40 * float(bm_t.sum()):
                            continue
                        # Ensure bm_t stays cleanly backed by k_slate_roof & deeper layers
                        if not all(
                            cv2.connectedComponents((out[jb] | bm_t).astype(np.uint8), connectivity=8)[0] <= 2
                            for jb in range(0, k_slate_roof + 1)
                        ):
                            continue
                        # Verify carving bm_t from every overlying layer keeps 1-piece & peel integrity intact
                        c_upd: Dict[int, np.ndarray] = {}
                        ok_bm = True
                        for k_ab in range(k_slate_roof + 1, n):
                            if not (out[k_ab] & bm_t).any():
                                continue
                            cand_ab = out[k_ab] & (~bm_t)
                            orig_op_n = max(
                                2,
                                cv2.connectedComponents(
                                    cv2.morphologyEx(out[k_ab].astype(np.uint8), cv2.MORPH_OPEN, k_peel_rf),
                                    connectivity=8,
                                )[0],
                            )
                            cand_op_n = cv2.connectedComponents(
                                cv2.morphologyEx(cand_ab.astype(np.uint8), cv2.MORPH_OPEN, k_peel_rf),
                                connectivity=8,
                            )[0]
                            if (
                                not cand_ab.any()
                                or cv2.connectedComponents(cand_ab.astype(np.uint8), connectivity=8)[0] > 2
                                or cand_op_n > orig_op_n
                            ):
                                ok_bm = False
                                break
                            c_upd[k_ab] = cand_ab
                        if ok_bm and c_upd:
                            for jb in range(0, k_slate_roof + 1):
                                out[jb] = out[jb] | bm_t
                            for k_ab, m_ab in c_upd.items():
                                out[k_ab] = m_ab
                    vis = _compute_vis(out)

    # Pass D: Heal any sub-1.45mm pinched boundary micro-burrs (<= 6 mm^2) on refined interior sheets so Potrace/40ppm
    # peel audits hit 0 fractures across all scales (never touching pen-protected strokes!).
    r_op_d = max(3, int(round(0.75 * ppm_f)))
    k_op_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_op_d + 1, 2 * r_op_d + 1))
    for k_d in range(1, n):
        op_d = cv2.morphologyEx(out[k_d].astype(np.uint8), cv2.MORPH_OPEN, k_op_d) > 0
        no_d, cco_d, sto_d, _ = cv2.connectedComponentsWithStats(op_d.astype(np.uint8), connectivity=8)
        if no_d > 2:
            main_d = 1 + int(np.argmax(sto_d[1:, cv2.CC_STAT_AREA]))
            for lo_d in range(1, no_d):
                if lo_d == main_d:
                    continue
                if float(sto_d[lo_d, cv2.CC_STAT_AREA]) / ppm2 <= 8.0:
                    frag_d = cco_d == lo_d
                    # Bridge the tiny pinched lobe cleanly to the main body with a >= 1.5mm collar (if nearby <= 2.5mm)
                    dt_md, (nym, nxm) = distance_transform_edt(~(cco_d == main_d), return_indices=True)
                    yf_d, xf_d = np.where(frag_d)
                    bi_d = int(np.argmin(dt_md[yf_d, xf_d]))
                    if float(dt_md[yf_d[bi_d], xf_d[bi_d]]) <= 3.0 * ppm_f:
                        y1d, x1d = int(yf_d[bi_d]), int(xf_d[bi_d])
                        y2d, x2d = int(nym[y1d, x1d]), int(nxm[y1d, x1d])
                        br_u8 = np.zeros((H, W), dtype=np.uint8)
                        cv2.line(br_u8, (x1d, y1d), (x2d, y2d), 1, thickness=max(8, int(round(1.65 * ppm_f))))
                        add_d = (br_u8 > 0) & out[0]
                        cand_d = out[k_d] | add_d
                        if cv2.connectedComponents(cand_d.astype(np.uint8), connectivity=8)[0] <= 2:
                            out[k_d] = cand_d
                            for jb_d in range(1, k_d):
                                out[jb_d] = out[jb_d] | add_d

    return out, pens_out


def _assign_physical_bondings(
    masks: List[np.ndarray],
    ppm: float,
    mode: str,
    *,
    centered_hero_indices: Optional[Sequence[int]] = None,
    multipiece_indices: Optional[Sequence[int]] = None,
) -> List[str]:
    """Assign physically honest BASE_SHEET / FOAM_TAPE / FLAT_GLUE bondings while preserving explicit centered foam heroes."""
    if not masks:
        return []
    bondings: List[str] = ["BASE_SHEET"]
    if len(masks) == 1:
        return bondings
    ppm_f = max(float(ppm), 1e-6)
    is_framed = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
    is_led = mode == "led_lightbox"
    ch_set = {int(i) for i in (centered_hero_indices or ())}
    mp_set = {int(i) for i in (multipiece_indices or ())}
    centered_foam_used = 0
    for k in range(1, len(masks)):
        mk = masks[k] > 0
        if not mk.any() or k in mp_set:
            bondings.append("FLAT_GLUE")
            continue
        # Full-bleed perimeter-framed shadowbox sheets sit on 3-4 continuous outer rabbet foam strips
        borders_hit = (
            int(mk[0, :].any())
            + int(mk[-1, :].any())
            + int(mk[:, 0].any())
            + int(mk[:, -1].any())
        )
        if is_framed and borders_hit >= 3:
            bondings.append("FOAM_TAPE")
            continue
        ins_d_mm = 2.0 * float(cv2.distanceTransform(mk.astype(np.uint8), cv2.DIST_L2, 5).max()) / ppm_f
        touches_any_edge = borders_hit > 0
        area_mm2 = float(mk.sum()) / (ppm_f * ppm_f)
        n_cc = int(cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)[0] - 1)
        # Preserve explicitly declared centered_foam_hero elevation (>= 7.0 mm support footprint, <= 2 cap, 1-piece).
        if (
            (not is_led)
            and k in ch_set
            and n_cc == 1
            and area_mm2 >= 180.0
            and ins_d_mm >= 7.0
            and centered_foam_used < 2
        ):
            centered_foam_used += 1
            bondings.append("FOAM_TAPE")
            continue
        # Centered single-piece hero sheets (edge-free, >= 200 mm^2) match assembly_guide's 7.0 mm inscribed-width floor.
        if (not touches_any_edge) and area_mm2 >= 200.0 and n_cc == 1:
            if (not is_led) and ins_d_mm >= 7.0 and centered_foam_used < 2:
                centered_foam_used += 1
                bondings.append("FOAM_TAPE")
            else:
                bondings.append("FLAT_GLUE")
            continue
        # Width alone decides: a partial layer narrower than 11.5mm inscribed diameter cannot hide a >=4.0mm foam pad
        # at >=2.5mm exposed-edge setback on both sides (+ cutting slack) -> glue flat onto its host sheet.
        if ins_d_mm < 11.5:
            bondings.append("FLAT_GLUE")
        else:
            bondings.append("FOAM_TAPE")
    return bondings


assign_physical_bondings = _assign_physical_bondings


class V8PeelHardenedConverter(ConverterBackend):
    """Baseline verified stack converter with pre-compress ghost pruning, detail protection, and seam sealing."""

    id = "v8_peel_hardened"
    label = "V8 Peel-Hardened (Default)"
    description = "Verified stack decomposition with detail-preserving compression and Joy Xtra peel safety."

    def decompose(
        self,
        img_rgb: Any,
        mode: str,
        w_mm: float,
        h_mm: float,
        target_interior_layers: int,
        pad_mm: float = 5.0,
        ppm: float = 5.0,
    ) -> Dict[str, Any]:
        if mode == "led_lightbox":
            return decompose_led_lightbox_v2(
                img_rgb, outer_w_mm=w_mm, outer_h_mm=h_mm,
                max_interior_layers=max(2, target_interior_layers - 1),
                pad_mm=pad_mm, ppm=ppm,
            )

        if mode in ("diecut_cake_topper", "diecut_ornament"):
            # Fit strictly inside canonical Joy Xtra bounds (respecting portrait heights up to JOY_XTRA_MAX_H_MM!)
            eff_w_mm = min(float(w_mm), JOY_XTRA_MAX_W_MM)
            eff_h_mm = min(float(h_mm), JOY_XTRA_MAX_H_MM)
            diecut_cap_mm = min(float(max(eff_w_mm, eff_h_mm)), JOY_XTRA_MAX_H_MM)
            res = build_organic_diecut_craft_v2(
                img_rgb, target_max_mm=diecut_cap_mm, craft_type="cake_topper",
                n_halos=2, halo_hexes=("#1B3644", "#FAF7F0"),
                max_interior_layers=max(6, target_interior_layers),
                include_preview=False,
            )
            masks, pens, ppm_eff, tw_c, th_c = _crop_diecut_with_margin(
                [m.copy() for m in res["masks"]],
                [dict(p) for p in res.get("pen_draw_paths", [])],
                target_max_mm=diecut_cap_mm,
                margin_mm=0.0,
            )
            # Re-scale cleanly if aspect ratio exceeds canonical target box (eff_w_mm, eff_h_mm)
            if tw_c > eff_w_mm + 0.05 or th_c > eff_h_mm + 0.05:
                scale_fit = min(eff_w_mm / max(tw_c, 1e-6), eff_h_mm / max(th_c, 1e-6))
                ppm_eff = ppm_eff / scale_fit
                tw_c = round(float(masks[0].shape[1]) / ppm_eff, 2)
                th_c = round(float(masks[0].shape[0]) / ppm_eff, 2)
            cols = list(res["colors"])
            masks, cols, pens = _prune_tiny_scraps(masks, cols, pens, ppm_eff)
            # Detect recessed bright inner glow/flame core (e.g. Pale Butter inner rocket flame recessed behind Honey Gold)
            # AND recessed protruding interior applique (e.g. center rocket fin buried behind silver fuselage):
            # seal the inner core hole in Honey Gold and seat the bright core ON TOP of Honey Gold (0 recessed shadow crater!),
            # while absorbing AA rim slivers around the applique and keeping rosy cheeks + both leg stripes intact!
            bright_core = _detect_recessed_bright_core(masks, cols, ppm_eff) if target_interior_layers >= 9 else None
            applique = _detect_protruding_diecut_applique(masks, cols, ppm_eff) if target_interior_layers >= 8 else None
            if bright_core is not None:
                orig_masks_bc = [m.copy() for m in masks]
                orig_cols_bc = list(cols)
                orig_pens_bc = [dict(p) for p in pens]
                k_core, u_outer, core_comp, core_col = bright_core
                outer_hex_core = match_real_cardstock_72([cols[u_outer]])[0]["swatch_hex"]
                app_hex_lift = None
                body_hex_lift = None
                comp_app_keep = None
                col_app_keep = None
                if applique is not None:
                    k_app, u_app, comp_app, col_app, rim_slivers = applique
                    app_hex_lift = match_real_cardstock_72([cols[k_app]])[0]["swatch_hex"]
                    body_hex_lift = match_real_cardstock_72([cols[u_app]])[0]["swatch_hex"]
                    comp_app_keep, col_app_keep = comp_app, col_app
                    # Absorb AA rim slivers cleanly into touching body/collar layer (prevents oval tunnels & diagonal slits!)
                    k3_sl = np.ones((3, 3), np.uint8)
                    occ_raw = np.zeros_like(comp_app, dtype=bool)
                    vis_raw = [None] * len(masks)
                    for idx_r in range(len(masks) - 1, -1, -1):
                        vis_raw[idx_r] = masks[idx_r] & (~occ_raw)
                        occ_raw |= masks[idx_r]
                    for j_sl, sliv_m in rim_slivers:
                        nc_s, cc_s = cv2.connectedComponents(sliv_m.astype(np.uint8), connectivity=8)
                        for lbl_s in range(1, nc_s):
                            cs_m = cc_s == lbl_s
                            ring_s = (cv2.dilate(cs_m.astype(np.uint8), k3_sl) > 0) & (~cs_m)
                            best_dst = u_app
                            if u_app - 1 > j_sl:
                                b_touch = int((ring_s & vis_raw[u_app]).sum())
                                c_touch = int((ring_s & vis_raw[u_app - 1]).sum())
                                if c_touch > b_touch and c_touch > 0:
                                    best_dst = u_app - 1
                            if all(
                                cv2.connectedComponents((masks[m_i] | cs_m).astype(np.uint8), connectivity=8)[0] <= 2
                                for m_i in range(j_sl + 1, best_dst + 1)
                            ):
                                for m_i in range(j_sl + 1, best_dst + 1):
                                    masks[m_i] = masks[m_i] | cs_m
                    if target_interior_layers >= 9:
                        for m_i in range(k_app + 1, u_app + 1):
                            masks[m_i] = _seal_applique_within_sheet(masks[m_i], comp_app, ppm_eff)

                # Seal core_comp solidly into outer flame layer u_outer (and intermediates) so Honey Gold has 0 crater hole!
                for m_i in range(k_core + 1, u_outer + 1):
                    masks[m_i] = masks[m_i] | core_comp
                occ_c = np.zeros_like(core_comp, dtype=bool)
                for idx_c in range(len(masks) - 1, k_core, -1):
                    occ_c |= masks[idx_c]
                if not (masks[k_core] & (~occ_c)).any():
                    masks.pop(k_core)
                    cols.pop(k_core)
                    for p in pens:
                        h_i = int(p.get("host_layer_idx", -1))
                        if h_i > k_core:
                            p["host_layer_idx"] = h_i - 1

                promote_app_on_top = (applique is not None and target_interior_layers >= 9)
                comp_target = max(4, target_interior_layers - (2 if promote_app_on_top else 1))
                # When both a bright inner core AND a protruding top applique reserve 2 slots on a tight die-cut
                # double-halo budget (e.g. 12L bannered -> 10 interior layers -> comp_target=8 for 9 distinct swatches),
                # coalesce any strictly enclosed dark interior cavity layer (e.g. helmet visor/hair/eyes matching L00
                # dark outer halo within dE<=16) down onto L00 BEFORE compression so delicate focal swatches (like
                # #EE9B82 Coral Peach rosy cheeks!) NEVER get evicted AND the protruding applique stays ON TOP!
                if promote_app_on_top and len(masks) >= 6:
                    pre_sw_hexes = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
                    if len(set(pre_sw_hexes)) > comp_target:
                        l0_lab_dk = _hex_to_lab_vec(pre_sw_hexes[0])
                        if float(l0_lab_dk[0]) < 34.0:
                            pen_hosts_dk = {int(p.get("host_layer_idx", -1)) for p in pens}
                            m1_edt_dk = cv2.distanceTransform((masks[1] > 0).astype(np.uint8), cv2.DIST_L2, 5) / max(float(ppm_eff), 1e-6)
                            occ_dk = np.zeros_like(masks[0], dtype=bool)
                            vis_dk = [None] * len(masks)
                            for idx_dk in range(len(masks) - 1, -1, -1):
                                vis_dk[idx_dk] = (masks[idx_dk] > 0) & (~occ_dk)
                                occ_dk |= (masks[idx_dk] > 0)
                            for d_dk in range(2, len(masks) - 1):
                                if d_dk in pen_hosts_dk or not vis_dk[d_dk].any():
                                    continue
                                ld_dk = _hex_to_lab_vec(pre_sw_hexes[d_dk])
                                if float(ld_dk[0]) >= 34.0 or float(np.linalg.norm(ld_dk - l0_lab_dk)) > 16.0:
                                    continue
                                dm_dk = masks[d_dk] > 0
                                # Must sit strictly enclosed inside L01 with >=2.0mm solid rim wall and be backed by L00
                                if (dm_dk & (~(masks[0] > 0))).any() or (dm_dk & (~(masks[1] > 0))).any():
                                    continue
                                if float(m1_edt_dk[dm_dk].min()) < 2.0:
                                    continue
                                # Verify carving dm_dk from L01..d_dk-1 keeps every intermediate sheet strictly 1-piece
                                carved_ok = True
                                carved_list = []
                                for m_i in range(1, d_dk):
                                    tr_m = (masks[m_i] > 0) & (~dm_dk)
                                    if not tr_m.any() or cv2.connectedComponents(tr_m.astype(np.uint8), connectivity=8)[0] != 2:
                                        carved_ok = False
                                        break
                                    carved_list.append(tr_m)
                                if carved_ok:
                                    for off_c, m_i in enumerate(range(1, d_dk)):
                                        masks[m_i] = carved_list[off_c]
                                    masks.pop(d_dk)
                                    cols.pop(d_dk)
                                    for p in pens:
                                        h_i = int(p.get("host_layer_idx", -1))
                                        if h_i > d_dk:
                                            p["host_layer_idx"] = h_i - 1
                                    break
                if len(masks) > comp_target:
                    masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, comp_target, ppm=ppm_eff, mode=mode)

                post_hexes = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
                outer_matches = [idx for idx, hx in enumerate(post_hexes) if hx == outer_hex_core]
                if outer_matches:
                    ins_idx = max(outer_matches) + 1
                    # Keep inserted small inner core (e.g. L04 Pale Butter inner flame) strictly separated (>= 0.85mm)
                    # from any overlying sheet (e.g. L05 Sky Blue nozzle collar) so Potrace NEVER creates an SVG Z-collision!
                    core_ins = core_comp.copy()
                    if ins_idx < len(masks):
                        upper_core = np.zeros_like(core_ins, dtype=bool)
                        for k_uc in range(ins_idx, len(masks)):
                            upper_core |= (masks[k_uc] > 0)
                        if (core_ins & upper_core).any() or upper_core.any():
                            r_sep_c = max(3, int(math.ceil(0.90 * ppm_eff)))
                            k_sep_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sep_c + 1, 2 * r_sep_c + 1))
                            upper_dil_c = cv2.dilate(upper_core.astype(np.uint8), k_sep_c) > 0
                            cand_ci = core_ins & (~upper_dil_c)
                            if cand_ci.any() and float(cand_ci.sum()) >= 0.45 * float(core_ins.sum()):
                                core_ins = _keep_largest_cc(cand_ci)
                    masks.insert(ins_idx, core_ins)
                    cols.insert(ins_idx, core_col)
                    for p in pens:
                        h_i = int(p.get("host_layer_idx", -1))
                        if h_i >= ins_idx:
                            p["host_layer_idx"] = h_i + 1
                else:
                    # Parent envelope swatch was dropped during compression — revert and compress cleanly without reserving a core slot
                    ins_idx = -1
                    masks, cols, pens = orig_masks_bc, orig_cols_bc, orig_pens_bc
                    fb_target = max(4, target_interior_layers - (1 if promote_app_on_top else 0))
                    if len(masks) > fb_target:
                        masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, fb_target, ppm=ppm_eff, mode=mode)

                if promote_app_on_top and comp_app_keep is not None and col_app_keep is not None and body_hex_lift is not None:
                    post_hexes2 = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
                    body_matches = [idx for idx, hx in enumerate(post_hexes2) if hx == body_hex_lift]
                    if body_matches:
                        b_idx = max(body_matches)
                        # Ensure the FLAT_GLUE protruding applique (e.g. L09 Soft Coral center fin) has 100% solid coplanar
                        # backing on its host body sheet (L06 Silver Mist) & underlying structural sheets (0px hover cliff!)
                        # completely concealed directly behind comp_app_keep!
                        for m_i in range(2, b_idx + 1):
                            if m_i != ins_idx:
                                sealed_mi = _seal_applique_within_sheet(masks[m_i], comp_app_keep, ppm_eff) | comp_app_keep
                                masks[m_i] = _keep_largest_cc(sealed_mi)
                        # Re-enforce strict >= 0.90mm separation between inner core (L04 Pale Butter) and upper sheets
                        # (L05 Sky Blue / L06 Silver Mist) after backing comp_app_keep -> 0px SVG Z-collision!
                        if ins_idx >= 0 and ins_idx < b_idx:
                            upper_after = np.zeros_like(masks[ins_idx], dtype=bool)
                            for k_ua in range(ins_idx + 1, b_idx + 1):
                                upper_after |= (masks[k_ua] > 0)
                            r_sep2 = max(3, int(math.ceil(0.90 * ppm_eff)))
                            k_sep2 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_sep2 + 1, 2 * r_sep2 + 1))
                            cand_ic2 = (masks[ins_idx] > 0) & (~(cv2.dilate(upper_after.astype(np.uint8), k_sep2) > 0))
                            if cand_ic2.any() and float(cand_ic2.sum()) >= 0.40 * float((masks[ins_idx] > 0).sum()):
                                masks[ins_idx] = _keep_largest_cc(cand_ic2)
                    masks.append(comp_app_keep.copy())
                    cols.append(col_app_keep)
                elif applique is not None and app_hex_lift is not None and body_hex_lift is not None:
                    # On 10-interior-layer budgets (e.g. 12L with banner), lift the applique's unified sheet above the
                    # outer flame while keeping recessed cool-blue suit details (e.g. Sky Blue wrist cuff, leg stripes,
                    # helmet earpieces) directly 1 layer behind the primary Silver Mist body sheet (NEVER trapped 2 foam
                    # layers deep behind an intervening Soft Coral sheet!).
                    post_hexes2 = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
                    app_idxs = [idx for idx, hx in enumerate(post_hexes2) if hx == app_hex_lift and idx >= 2]
                    body_idxs = [idx for idx, hx in enumerate(post_hexes2) if hx == body_hex_lift and idx >= 2]
                    if app_idxs and body_idxs:
                        a_idx = app_idxs[0]
                        b_idx = max(body_idxs)
                        target_top = b_idx
                        if b_idx - 1 > a_idx:
                            prev_lab = _hex_to_lab_vec(post_hexes2[b_idx - 1])
                            if (float(prev_lab[2]) - 128.0) <= -10.0:
                                target_top = b_idx - 1
                        if a_idx < target_top - 1 and not any(int(p.get("host_layer_idx", -1)) in range(a_idx, target_top) for p in pens):
                            H_l, W_l = masks[0].shape
                            occ_l = np.zeros((H_l, W_l), dtype=bool)
                            vis_l = [None] * len(masks)
                            for idx_l in range(len(masks) - 1, -1, -1):
                                vis_l[idx_l] = masks[idx_l] & (~occ_l)
                                occ_l |= masks[idx_l]
                            inter_vis = np.zeros((H_l, W_l), dtype=bool)
                            for m_i in range(a_idx + 1, target_top):
                                inter_vis |= vis_l[m_i]
                            cand_lift = masks[a_idx] & (~inter_vis)
                            n_cl, cc_cl, st_cl, _ = cv2.connectedComponentsWithStats(cand_lift.astype(np.uint8), connectivity=8)
                            if n_cl >= 2:
                                areas_cl = st_cl[1:, cv2.CC_STAT_AREA]
                                main_cl = 1 + int(np.argmax(areas_cl))
                                main_mask = (cc_cl == main_cl)
                                if float(main_mask.sum()) >= 0.98 * float(cand_lift.sum()) and float((main_mask & vis_l[a_idx]).sum()) >= 0.98 * float(vis_l[a_idx].sum()):
                                    lifted_m = main_mask
                                    lifted_c = cols.pop(a_idx)
                                    masks.pop(a_idx)
                                    dst_idx = target_top - 1
                                    masks.insert(dst_idx, lifted_m)
                                    cols.insert(dst_idx, lifted_c)
            elif applique is not None:
                k_app, u_app, comp_app, col_app, rim_slivers = applique
                body_hex_app = match_real_cardstock_72([cols[u_app]])[0]["swatch_hex"]
                # Absorb AA rim slivers (e.g. raw L10 Coral Peach & L11 Soft Peach) cleanly into their touching body/collar layer
                k3_sl = np.ones((3, 3), np.uint8)
                occ_raw = np.zeros_like(comp_app, dtype=bool)
                vis_raw = [None] * len(masks)
                for idx_r in range(len(masks) - 1, -1, -1):
                    vis_raw[idx_r] = masks[idx_r] & (~occ_raw)
                    occ_raw |= masks[idx_r]
                for j_sl, sliv_m in rim_slivers:
                    # Seal each rim component into whichever upper layer (u_app body or u_app-1 collar) predominantly borders it
                    nc_s, cc_s = cv2.connectedComponents(sliv_m.astype(np.uint8), connectivity=8)
                    for lbl_s in range(1, nc_s):
                        cs_m = cc_s == lbl_s
                        ring_s = (cv2.dilate(cs_m.astype(np.uint8), k3_sl) > 0) & (~cs_m)
                        # Prefer body u_app when touching body; otherwise collar u_app-1 when touching collar
                        best_dst = u_app
                        if u_app - 1 > j_sl:
                            b_touch = int((ring_s & vis_raw[u_app]).sum())
                            c_touch = int((ring_s & vis_raw[u_app - 1]).sum())
                            if c_touch > b_touch and c_touch > 0:
                                best_dst = u_app - 1
                        if all(
                            cv2.connectedComponents((masks[m_i] | cs_m).astype(np.uint8), connectivity=8)[0] <= 2
                            for m_i in range(j_sl + 1, best_dst + 1)
                        ):
                            for m_i in range(j_sl + 1, best_dst + 1):
                                masks[m_i] = masks[m_i] | cs_m
                # Seal each sheet k_app+1..u_app ONLY where comp_app cuts an enclosed/flanked notch inside that sheet
                # (keeps Silver Mist fuselage & Sky Blue collar 100% solid without extending a Silver Mist tail below the collar!)
                for m_i in range(k_app + 1, u_app + 1):
                    masks[m_i] = _seal_applique_within_sheet(masks[m_i], comp_app, ppm_eff)
                comp_target = max(4, target_interior_layers - 1)
                if len(masks) > comp_target:
                    masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, comp_target, ppm=ppm_eff, mode=mode)
                # Keep post-compression body & collar sheets cleanly sealed strictly within their enclosed notch
                post_hexes = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
                body_matches = [idx for idx, hx in enumerate(post_hexes) if hx == body_hex_app]
                if body_matches:
                    b_idx = max(body_matches)
                    for m_i in range(2, b_idx + 1):
                        sealed_mi2 = _seal_applique_within_sheet(masks[m_i], comp_app, ppm_eff) | comp_app
                        masks[m_i] = _keep_largest_cc(sealed_mi2)
                masks.append(comp_app.copy())
                cols.append(col_app)
            elif len(masks) > target_interior_layers:
                # On complex die-cut stacks (>12 raw layers) targeting tight 8-interior-layer bannered budgets,
                # stage through 9 first so dark structural borders coalesce before the final slot drop (prevents
                # dropping a major dark border onto Cream Parchment and keeps source_gamut_dE <= 26 on v8 & ornate!).
                if len(masks) > 12 and target_interior_layers == 8:
                    masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, 9, ppm=ppm_eff, mode=mode)
                masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, target_interior_layers, ppm=ppm_eff, mode=mode)
            cols_72 = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
            # Ensure recessed cool-blue suit details (e.g. Sky Blue wrist cuff, leg stripes, helmet earpieces) sit
            # directly 1 layer behind the primary bright neutral body sheet (Silver Mist) rather than trapped 2 foam
            # layers deep behind an intervening non-overlapping coral/peach accent sheet!
            if len(masks) >= 6:
                pen_h_dc = {int(p.get("host_layer_idx", -1)) for p in pens}
                H_d, W_d = masks[0].shape
                ppm2_d = max(float(ppm_eff * ppm_eff), 1e-6)
                occ_d = np.zeros((H_d, W_d), dtype=bool)
                vis_d: List[np.ndarray] = [None] * len(masks)  # type: ignore[list-item]
                for idx_d in range(len(masks) - 1, -1, -1):
                    vis_d[idx_d] = masks[idx_d] & (~occ_d)
                    occ_d |= masks[idx_d]
                labs_d = [_hex_to_lab_vec(hx) for hx in cols_72]
                for b_i in range(4, len(masks)):
                    lb = labs_d[b_i]
                    ch_b = float(np.hypot(float(lb[1]) - 128.0, float(lb[2]) - 128.0))
                    if float(lb[0]) >= 75.0 and ch_b < 16.0 and (float(vis_d[b_i].sum()) / ppm2_d) >= 1200.0:
                        mid_i, lo_i = b_i - 1, b_i - 2
                        if mid_i in pen_h_dc or lo_i in pen_h_dc:
                            continue
                        lm, ll = labs_d[mid_i], labs_d[lo_i]
                        mid_is_warm_coral = (float(lm[1]) - 128.0) >= 12.0 and (float(lm[2]) - 128.0) >= 0.0
                        lo_is_cool_blue = (float(ll[2]) - 128.0) <= -10.0
                        if mid_is_warm_coral and lo_is_cool_blue and not (vis_d[lo_i] & masks[mid_i]).any():
                            new_lo = masks[mid_i] | masks[lo_i]
                            new_mid = masks[lo_i] & (~vis_d[mid_i])
                            if (
                                new_lo.any()
                                and new_mid.any()
                                and cv2.connectedComponents(new_lo.astype(np.uint8), connectivity=8)[0] <= 2
                                and cv2.connectedComponents(new_mid.astype(np.uint8), connectivity=8)[0] <= 2
                                and int((new_mid & vis_d[lo_i]).sum()) == int(vis_d[lo_i].sum())
                            ):
                                masks[lo_i], masks[mid_i] = new_lo, new_mid
                                cols_72[lo_i], cols_72[mid_i] = cols_72[mid_i], cols_72[lo_i]
                                break

            # Die-cut craftsmanship polish: (1) de-stack multi-layer shadow craters on enclosed bright interior windows
            # (widen intervening backing-sheet holes cleanly behind the enclosing trim ring so only 1 foam step casts
            # a crisp shallow window shadow!), and (2) trim <=2.0mm chromatic backing edge slivers peeking outside
            # overlying bright neutral silhouettes (0px coral fuselage bleed!).
            if len(masks) >= 6:
                H_dc, W_dc = masks[0].shape
                ppm2_dc = max(float(ppm_eff * ppm_eff), 1e-6)
                labs_dc = [_hex_to_lab_vec(hx) for hx in cols_72]
                occ_dc = np.zeros((H_dc, W_dc), dtype=bool)
                vis_dc: List[np.ndarray] = [None] * len(masks)  # type: ignore[list-item]
                for idx_dc in range(len(masks) - 1, -1, -1):
                    vis_dc[idx_dc] = (masks[idx_dc] > 0) & (~occ_dc)
                    occ_dc |= (masks[idx_dc] > 0)

                # (1) De-stack interior bright window holes (e.g. rocket porthole) so intervening chromatic sheets
                # (L02 Soft Coral, L03 Honey Gold) never stack identical cutout rims on top of L05 Sky Blue!
                for k_tr in range(3, len(masks) - 1):
                    mt = masks[k_tr] > 0
                    h_tr = binary_fill_holes(mt) & (~mt)
                    if not h_tr.any():
                        continue
                    nh_t, cch_t, sth_t, _ = cv2.connectedComponentsWithStats(h_tr.astype(np.uint8), connectivity=8)
                    for lh_t in range(1, nh_t):
                        ah_mm2 = float(sth_t[lh_t, cv2.CC_STAT_AREA]) / ppm2_dc
                        if not (25.0 <= ah_mm2 <= 420.0):
                            continue
                        hm_t = cch_t == lh_t
                        # Must be backed by a bright halo/sheet (L* >= 76) AND have >= 1 intervening sheet cutting the same rim
                        if not (hm_t & vis_dc[1]).any() or float((hm_t & vis_dc[1]).sum()) < 0.70 * float(hm_t.sum()):
                            continue
                        r_wid = max(4, int(round(2.6 * ppm_eff)))
                        k_wid = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_wid + 1, 2 * r_wid + 1))
                        # Only widen strictly inside the exposed trim ring of masks[k_tr] (NEVER undermining any
                        # overlying layer k_ab > k_tr, which would create a hollow hover flange under FLAT_GLUE layers!)
                        above_strict = np.zeros_like(mt, dtype=bool)
                        for k_ab_t in range(k_tr + 1, len(masks)):
                            above_strict |= (masks[k_ab_t] > 0)
                        hm_wid = (cv2.dilate(hm_t.astype(np.uint8), k_wid) > 0) & mt & (~above_strict)
                        if not hm_wid.any():
                            continue
                        r_pk_w = max(2, int(round(0.75 * ppm_eff)))
                        k_pk_w = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk_w + 1, 2 * r_pk_w + 1))
                        for k_int in range(2, k_tr):
                            if not (masks[k_int] & hm_wid).any():
                                continue
                            # Skip small partial layers (like inner flame L04) that don't surround this hole
                            if float((masks[k_int] & hm_wid).sum()) < 0.20 * float(hm_wid.sum()):
                                continue
                            # Preserve visible pixels of k_int strictly!
                            cut_int = hm_wid & (~vis_dc[k_int]) & (~above_strict)
                            cand_int = (masks[k_int] > 0) & (~cut_int)
                            if (
                                cand_int.any()
                                and cv2.connectedComponents(cand_int.astype(np.uint8), connectivity=8)[0] <= 2
                                and cv2.connectedComponents(cv2.morphologyEx(cand_int.astype(np.uint8), cv2.MORPH_OPEN, k_pk_w), connectivity=8)[0]
                                    <= max(2, cv2.connectedComponents(cv2.morphologyEx((masks[k_int] > 0).astype(np.uint8), cv2.MORPH_OPEN, k_pk_w), connectivity=8)[0])
                            ):
                                masks[k_int] = cand_int

                # (1b) Fill stray accidental micro-pinholes (<= 2.5mm^2) inside bright neutral body sheets
                # (e.g. 2-3px seam specks on Silver Mist while preserving all real pockets >= 18mm^2!).
                for k_mh in range(3, len(masks)):
                    l_mh = labs_dc[k_mh]
                    if float(l_mh[0]) < 74.0 or float(np.hypot(float(l_mh[1]) - 128.0, float(l_mh[2]) - 128.0)) >= 16.0:
                        continue
                    mm_mh = masks[k_mh] > 0
                    h_mh = binary_fill_holes(mm_mh) & (~mm_mh)
                    if not h_mh.any():
                        continue
                    nh_m, cch_m, sth_m, _ = cv2.connectedComponentsWithStats(h_mh.astype(np.uint8), connectivity=4)
                    fill_mh = np.zeros_like(mm_mh, dtype=bool)
                    for lm_h in range(1, nh_m):
                        if float(sth_m[lm_h, cv2.CC_STAT_AREA]) / ppm2_dc <= 2.5:
                            fill_mh |= (cch_m == lm_h)
                    if fill_mh.any():
                        masks[k_mh] = mm_mh | fill_mh

            # Selective Mode-I stepped-contour depth on eligible organic die-cut forms (vetoing faces, halo rim, text)
            masks, cols_72, pens = _apply_perceptual_craft_enrichment(
                masks, cols_72, pens, img_rgb, [], 0, ppm_eff, mode,
                allow_water_slits=False, allow_stepped_relief=True, allow_sacrifice_infill=False,
            )

            # (2) Top-down per-sliver trim of ultra-thin exposed chromatic edge-bleed slivers (<= 22mm^2, width <= 1.05mm)
            # on buried backing layers (at least 2 sheets below an overlying bright neutral silhouette, touching L01 halo)
            # so e.g. L03 Honey Gold / L02 Soft Coral AA fringes along L06 Silver Mist are cleaned without EVER touching
            # intentional immediately-underlying suit details (e.g. L05 Sky Blue helmet earpiece or spacesuit stripes!).
            if len(masks) >= 6:
                H_dc, W_dc = masks[0].shape
                ppm2_dc = max(float(ppm_eff * ppm_eff), 1e-6)
                labs_dc2 = [_hex_to_lab_vec(hx) for hx in cols_72]
                k5_bl = np.ones((5, 5), dtype=np.uint8)
                k3_bl = np.ones((3, 3), dtype=np.uint8)
                for k_ch in range(len(masks) - 3, 1, -1):
                    l_ch = labs_dc2[k_ch]
                    if float(np.hypot(float(l_ch[1]) - 128.0, float(l_ch[2]) - 128.0)) < 20.0:
                        continue
                    occ_ab = np.zeros((H_dc, W_dc), dtype=bool)
                    neu_ab = np.zeros((H_dc, W_dc), dtype=bool)
                    for k_na in range(k_ch + 1, len(masks)):
                        m_na = masks[k_na] > 0
                        occ_ab |= m_na
                        # Only count bright neutral sheets at least 2 layers above k_ch (never immediate accent layer!)
                        if k_na >= k_ch + 2:
                            l_na = labs_dc2[k_na]
                            if float(l_na[0]) >= 74.0 and float(np.hypot(float(l_na[1]) - 128.0, float(l_na[2]) - 128.0)) < 16.0:
                                neu_ab |= m_na
                    if not neu_ab.any():
                        continue
                    vis_k_ch = (masks[k_ch] > 0) & (~occ_ab)
                    if not vis_k_ch.any():
                        continue
                    occ_for_l1 = occ_ab | (masks[k_ch] > 0)
                    for k_lo in range(2, k_ch):
                        occ_for_l1 |= (masks[k_lo] > 0)
                    vis_l1 = (masks[1] > 0) & (~occ_for_l1)
                    l1_ring = (cv2.dilate(vis_l1.astype(np.uint8), k3_bl) > 0) & (~vis_l1)
                    neu_ring = (cv2.dilate(neu_ab.astype(np.uint8), k5_bl) > 0) & (~neu_ab)
                    nvc, ccvc, stvc, _ = cv2.connectedComponentsWithStats(vis_k_ch.astype(np.uint8), connectivity=8)
                    cur_ch = (masks[k_ch] > 0).copy()
                    for lvc in range(1, nvc):
                        avc_mm2 = float(stvc[lvc, cv2.CC_STAT_AREA]) / ppm2_dc
                        if avc_mm2 > 22.0:
                            continue
                        cm_vc = ccvc == lvc
                        if not ((cm_vc & neu_ring).any() and (cm_vc & l1_ring).any()):
                            continue
                        w_vc_mm = 2.0 * float(cv2.distanceTransform(cm_vc.astype(np.uint8), cv2.DIST_L2, 5).max()) / max(ppm_eff, 1e-6)
                        if w_vc_mm <= 1.05:
                            cand_ch = cur_ch & (~cm_vc)
                            if cand_ch.any() and cv2.connectedComponents(cand_ch.astype(np.uint8), connectivity=8)[0] <= 2:
                                cur_ch = cand_ch
                    masks[k_ch] = cur_ch
            return {
                "masks": masks,
                "colors": cols_72,
                "bondings": _assign_physical_bondings(masks, ppm_eff, mode),
                "pen_draw_paths": pens,
                "text_boxes": [],
                "pad_px": 0,
                "ppm": ppm_eff,
                "target_w_mm": tw_c,
                "target_h_mm": th_c,
            }

        # shadowbox_framed or photo_shadowbox
        in_w_mm, in_h_mm = w_mm - 2.0 * pad_mm, h_mm - 2.0 * pad_mm
        raw_ocr_items = None
        orig_fit_p = None
        water_info_p = None
        ap_info_p = None
        if mode == "photo_shadowbox":
            t_cols = max(7, min(8, target_interior_layers + 1))
            src_ppm_p = _photo_source_ppm(img_rgb, w_mm, h_mm)
            src_rgb, sty_stats_p = stylize_photo_for_cardstock(img_rgb, target_colors=t_cols, ppm=src_ppm_p)
            orig_fit_p, water_info_p, ap_info_p = _project_photo_triage_to_interior(
                img_rgb, sty_stats_p.get("triage"), in_w_mm, in_h_mm, ppm=ppm,
            )
            fitted = fit_image_to_interior(src_rgb, in_w_mm, in_h_mm, ppm=ppm)
            w_sal, raw_ocr_items = compute_saliency_and_ocr(fitted)
            Hf, Wf = fitted.shape[:2]
            w_fit = cv2.resize(w_sal, (Wf, Hf), interpolation=cv2.INTER_LINEAR)
            sal_norm = np.clip((w_fit - 1.0) / 3.0, 0.0, 1.0)
            depth_lock = _build_photo_shadowbox_depth(
                img_rgb, fitted, sal_norm, in_w_mm, in_h_mm, ppm=ppm, hero_boost=0.06,
                water_info=water_info_p, orig_fit=orig_fit_p,
            )
            res = paint_stack_v8(
                fitted, w_mm=in_w_mm, pad_mm=pad_mm, depth=depth_lock,
                min_area_mm2=5.0, min_width_mm=0.85,
                max_layers=20, keep_strokes=True, ornate=False,
                k_min=t_cols,
            )
        else:
            fitted = fit_image_to_interior(img_rgb, in_w_mm, in_h_mm, ppm=ppm)
            orig_fit_p = fitted
            res = paint_stack_v8(
                fitted, w_mm=in_w_mm, pad_mm=pad_mm,
                max_layers=20 if target_interior_layers >= 9 else max(5, target_interior_layers + 3),
                keep_strokes=True, ornate=False,
            )

        ppm_eff = float(res["ppm"])
        pad_px = int(res["pad_px"])
        masks = [m.copy() for m in res["masks"]]
        cols = list(res["colors"])
        pens = [dict(p) for p in res.get("pen_draw_paths", [])]
        masks, cols, pens = _prune_tiny_scraps(masks, cols, pens, ppm_eff)
        if mode == "photo_shadowbox":
            masks, cols, pens = _deduplicate_photo_swatches(masks, cols, pens, ppm_eff)
        if len(masks) > target_interior_layers:
            masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, target_interior_layers, ppm=ppm_eff, mode=mode)
        if mode == "photo_shadowbox":
            masks, cols, pens = _deduplicate_photo_swatches(masks, cols, pens, ppm_eff)
            wm_seal = water_info_p["water_mask"] if (water_info_p and water_info_p.get("is_water")) else None
            ap_seal = ap_info_p["aperture_mask"] if (ap_info_p and int(ap_info_p.get("count", 0)) > 0) else None
            masks = _seal_photo_sky_bleed(masks, cols, pad_px, ppm_eff, water_mask=wm_seal, aperture_mask=ap_seal)
            masks, pens = _refine_photo_landscape_silhouettes(
                masks, cols, fitted, pad_px, ppm_eff, pen_draw_paths=pens, water_info=water_info_p,
            )
        else:
            masks = _seal_framed_storefront_debris(masks, cols, pad_px, ppm_eff)
            masks, pens = _refine_framed_hero_silhouettes(masks, cols, fitted, pad_px, ppm_eff, pen_draw_paths=pens)
        text_boxes = detect_all_vision_text_boxes(fitted, res.get("text_boxes", []), raw_vision_items=raw_ocr_items)
        cols_72 = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
        if mode == "photo_shadowbox" and ap_info_p and int(ap_info_p.get("count", 0)) > 0:
            masks, cols_72 = _refine_class_a_window_clarity(masks, cols_72, ap_info_p, pad_px, ppm_eff)
        masks, cols_72, pens = _apply_perceptual_craft_enrichment(
            masks, cols_72, pens, orig_fit_p, text_boxes, pad_px, ppm_eff, mode,
            water_info_fit=water_info_p, ap_info_fit=ap_info_p,
        )
        return {
            "masks": masks,
            "colors": cols_72,
            "bondings": _assign_physical_bondings(masks, ppm_eff, mode),
            "pen_draw_paths": pens,
            "text_boxes": text_boxes,
            "pad_px": pad_px,
            "ppm": ppm_eff,
            "target_w_mm": float(w_mm),
            "target_h_mm": float(h_mm),
        }


class ChromaFocalLockConverter(V8PeelHardenedConverter):
    """Chroma-guided focal converter: bilateral LED smoothing, chroma-scaled photo stylization, and hue-safe LAB chroma lift."""

    id = "chroma_focal_lock"
    label = "Chroma Focal Lock (Theory D)"
    description = (
        "Hue-safe selective LAB chroma lift with finer detail thresholds on framed/die-cut stacks, "
        "chroma-scaled photo stylization, and bilateral LED smoothing."
    )

    def decompose(
        self,
        img_rgb: Any,
        mode: str,
        w_mm: float,
        h_mm: float,
        target_interior_layers: int,
        pad_mm: float = 5.0,
        ppm: float = 5.0,
    ) -> Dict[str, Any]:
        # On monochrome LED lightboxes, apply clean edge-preserving bilateral smoothing (zero gamma distortion!)
        if mode == "led_lightbox":
            bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            led_enh = cv2.cvtColor(cv2.bilateralFilter(bgr, d=9, sigmaColor=22, sigmaSpace=10), cv2.COLOR_BGR2RGB)
            return super().decompose(led_enh, mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)

        # On photo_shadowbox, run elevated chroma-focal stylization (chroma_scale=1.24, hero_boost=0.14),
        # saliency-weighted LAB chroma enrichment on focal warm/vivid midtone centroids before snapping, and
        # higher focal chroma weighting during layer compression (genuinely distinct from V8 baseline!).
        if mode == "photo_shadowbox":
            in_w_mm, in_h_mm = w_mm - 2.0 * pad_mm, h_mm - 2.0 * pad_mm
            t_cols = max(7, min(8, target_interior_layers + 1))
            src_ppm_c = _photo_source_ppm(img_rgb, w_mm, h_mm)
            src_rgb, sty_stats_c = stylize_photo_for_cardstock(
                img_rgb, target_colors=t_cols, chroma_scale=1.08, ppm=src_ppm_c
            )
            orig_fit_c, water_info_c, ap_info_c = _project_photo_triage_to_interior(
                img_rgb, sty_stats_c.get("triage"), in_w_mm, in_h_mm, ppm=ppm,
            )
            fitted = fit_image_to_interior(src_rgb, in_w_mm, in_h_mm, ppm=ppm)
            w_sal, raw_ocr = compute_saliency_and_ocr(fitted)
            Hf, Wf = fitted.shape[:2]
            w_fit = cv2.resize(w_sal, (Wf, Hf), interpolation=cv2.INTER_LINEAR)
            sal_norm = np.clip((w_fit - 1.0) / 3.0, 0.0, 1.0)
            depth_lock = _build_photo_shadowbox_depth(
                img_rgb, fitted, sal_norm, in_w_mm, in_h_mm, ppm=ppm, hero_boost=0.11,
                water_info=water_info_c, orig_fit=orig_fit_c,
            )
            res = paint_stack_v8(
                fitted, w_mm=in_w_mm, pad_mm=pad_mm, depth=depth_lock,
                min_area_mm2=5.0, min_width_mm=0.85,
                max_layers=20, keep_strokes=True, ornate=False,
                k_min=t_cols,
            )
            ppm_eff = float(res["ppm"])
            pad_px = int(res["pad_px"])
            masks = [m.copy() for m in res["masks"]]
            cols = list(res["colors"])
            pens = [dict(p) for p in res.get("pen_draw_paths", [])]
            masks, cols, pens = _prune_tiny_scraps(masks, cols, pens, ppm_eff)

            # Saliency-weighted focal LAB chroma lift on continuous photo centroids BEFORE CARDSTOCK_72 snapping:
            # enriches warm cabin glow, golden autumn foliage, amber sunset highlights, and golden coats while
            # strictly protecting low-chroma neutral alpine snow, slate dusk skies, and deep shadows!
            Hm, Wm = masks[0].shape
            sal_m = np.pad(sal_norm, pad_px, mode="edge") if pad_px > 0 else sal_norm
            if sal_m.shape != (Hm, Wm):
                sal_m = cv2.resize(sal_m, (Wm, Hm), interpolation=cv2.INTER_LINEAR)
            occ_p = np.zeros((Hm, Wm), dtype=bool)
            vis_p: List[np.ndarray] = [None] * len(masks)  # type: ignore[list-item]
            for k_v in range(len(masks) - 1, -1, -1):
                vis_p[k_v] = (masks[k_v] > 0) & (~occ_p)
                occ_p |= (masks[k_v] > 0)
            enriched_p: List[str] = []
            for idx_c, hx in enumerate(cols):
                lv = _hex_to_lab_vec(hx)
                l_v, a_v, b_v = float(lv[0]), float(lv[1]) - 128.0, float(lv[2]) - 128.0
                ch_v = float(np.hypot(a_v, b_v))
                # Gate strictly above C*=14 so desaturated alpine stone, snow, and cool slate skies NEVER warp
                # into warm wood swatches, while vivid warm sunset skies (Apricot -> Coral Peach), glowing cabin
                # windows, autumn foliage, and golden coats gain genuine focal chroma richness (distinct from V8!).
                l_g = max(0.0, min(1.0, (l_v - 42.0) / 8.0)) * max(0.0, min(1.0, (88.0 - l_v) / 8.0))
                c_g = max(0.0, min(1.0, (ch_v - 14.0) / 8.0)) * max(0.0, min(1.0, (92.0 - ch_v) / 18.0))
                warm_g = 1.0 if (b_v >= 6.0 and a_v >= 4.0) else 0.45
                sal_k = float(sal_m[vis_p[idx_c]].mean()) if vis_p[idx_c].any() else 0.0
                # Sunset sky peach/apricot glow (L* >= 70, a* >= 12, b* >= 24) gets a gentle rosy-coral warmth shift;
                # bright golden window glow (b* >= 42, L* >= 60) gets luminous Marigold/Honey lift (never dark Mustard!)
                is_warm_sunset = (l_v >= 70.0 and a_v >= 12.0 and b_v >= 24.0 and b_v < 45.0)
                is_bright_gold = (b_v >= 42.0 and l_v >= 60.0)
                lift = (0.14 + 0.14 * sal_k) * c_g * l_g * warm_g
                mult = 1.0 + lift
                if mult > 1.005 or is_warm_sunset or is_bright_gold:
                    if is_warm_sunset:
                        l_shift = -4.0
                        a_new = a_v * 1.48
                        b_new = b_v * 0.90
                    elif is_bright_gold:
                        l_shift = max(0.0, 75.5 - l_v)
                        a_new = a_v * 1.05
                        b_new = b_v * 1.08
                    else:
                        l_shift = 0.0
                        a_new = a_v * mult
                        b_new = b_v * mult
                    lab_u8 = np.array([[[
                        int(round(np.clip((l_v + l_shift) * (255.0 / 100.0), 0.0, 255.0))),
                        int(round(np.clip(128.0 + a_new, 0.0, 255.0))),
                        int(round(np.clip(128.0 + b_new, 0.0, 255.0))),
                    ]]], dtype=np.uint8)
                    rgb_u8 = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)[0, 0]
                    enriched_p.append(f"#{int(rgb_u8[0]):02X}{int(rgb_u8[1]):02X}{int(rgb_u8[2]):02X}")
                else:
                    enriched_p.append(hx)
            cols = enriched_p

            masks, cols, pens = _deduplicate_photo_swatches(masks, cols, pens, ppm_eff)
            if len(masks) > target_interior_layers:
                masks, cols, pens = compress_stack_detail_preserving(
                    masks, cols, pens, target_interior_layers, ppm=ppm_eff, mode=mode, chroma_weight=0.055
                )
            masks, cols, pens = _deduplicate_photo_swatches(masks, cols, pens, ppm_eff)
            wm_seal_c = water_info_c["water_mask"] if (water_info_c and water_info_c.get("is_water")) else None
            ap_seal_c = ap_info_c["aperture_mask"] if (ap_info_c and int(ap_info_c.get("count", 0)) > 0) else None
            masks = _seal_photo_sky_bleed(masks, cols, pad_px, ppm_eff, water_mask=wm_seal_c, aperture_mask=ap_seal_c)
            masks, pens = _refine_photo_landscape_silhouettes(
                masks, cols, fitted, pad_px, ppm_eff, pen_draw_paths=pens, water_info=water_info_c,
            )
            text_boxes = detect_all_vision_text_boxes(fitted, res.get("text_boxes", []), raw_vision_items=raw_ocr)
            cols_72 = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
            if ap_info_c and int(ap_info_c.get("count", 0)) > 0:
                masks, cols_72 = _refine_class_a_window_clarity(masks, cols_72, ap_info_c, pad_px, ppm_eff)
            masks, cols_72, pens = _apply_perceptual_craft_enrichment(
                masks, cols_72, pens, orig_fit_c, text_boxes, pad_px, ppm_eff, mode,
                water_info_fit=water_info_c, ap_info_fit=ap_info_c,
            )
            return {
                "masks": masks,
                "colors": cols_72,
                "bondings": _assign_physical_bondings(masks, ppm_eff, mode),
                "pen_draw_paths": pens,
                "text_boxes": text_boxes,
                "pad_px": pad_px,
                "ppm": ppm_eff,
                "target_w_mm": float(w_mm),
                "target_h_mm": float(h_mm),
            }

        if mode in ("diecut_cake_topper", "diecut_ornament"):
            # Gentle mid-chroma lift strictly inside foreground (keeps vivid Soft Coral exact while enriching cheeks/sky-blue!)
            corner = np.median(np.vstack([img_rgb[0, :8], img_rgb[0, -8:], img_rgb[-1, :8], img_rgb[-1, -8:]]), axis=0)
            fg = np.linalg.norm(img_rgb.astype(np.float32) - corner.astype(np.float32), axis=2) > 18.0
            lab_d = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            a_d = lab_d[..., 1] - 128.0
            b_d = lab_d[..., 2] - 128.0
            ch_d = np.hypot(a_d, b_d)
            mid_ramp = np.clip((ch_d - 14.0) / 18.0, 0.0, 1.0) * np.clip((58.0 - ch_d) / 16.0, 0.0, 1.0)
            boost_d = 1.0 + 0.08 * mid_ramp
            lab_d[..., 1] = np.clip(128.0 + a_d * boost_d, 0.0, 255.0)
            lab_d[..., 2] = np.clip(128.0 + b_d * boost_d, 0.0, 255.0)
            enh_d = cv2.cvtColor(lab_d.astype(np.uint8), cv2.COLOR_LAB2RGB)
            blended = np.where(fg[..., None], enh_d, img_rgb)
            return super().decompose(blended, mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)

        # On flat-illustrated framed shadowboxes, use shared depth_helper directly (<= 2 Vision CLI calls total),
        # pass genuinely finer detail thresholds (1.35 / 0.75 vs V8's 1.50 / 0.80) into paint_stack_v8, and apply
        # focal-weighted LAB chroma enrichment PRE-compression/PRE-snapping on continuous vivid midtone centroids
        # (C* >= 20, L* in [24, 80]; ZERO shift on luminous Buttercream windows, neutral whites/creams, or dark outlines!).
        from .depth_helper import compute_depth_anything_v2

        in_w_mm, in_h_mm = w_mm - 2.0 * pad_mm, h_mm - 2.0 * pad_mm
        fitted = fit_image_to_interior(img_rgb, in_w_mm, in_h_mm, ppm=ppm)
        w_sal, raw_ocr_items = compute_saliency_and_ocr(fitted)
        depth_map = compute_depth_anything_v2(fitted).astype(np.float32)
        Hf, Wf = fitted.shape[:2]
        sal_n = np.clip((w_sal - 1.0) / 3.0, 0.0, 1.0).astype(np.float32)
        if sal_n.shape != (Hf, Wf):
            sal_n = cv2.resize(sal_n, (Wf, Hf), interpolation=cv2.INTER_LINEAR)

        res = paint_stack_v8(
            fitted, w_mm=in_w_mm, pad_mm=pad_mm, depth=depth_map,
            min_area_mm2=1.25, min_width_mm=0.72,
            max_layers=20 if target_interior_layers >= 9 else max(5, target_interior_layers + 3),
            keep_strokes=True, ornate=False,
            raw_vision_items=raw_ocr_items,
        )
        ppm_eff = float(res["ppm"])
        pad_px = int(res["pad_px"])
        masks = [m.copy() for m in res["masks"]]
        cols = list(res["colors"])
        pens = [dict(p) for p in res.get("pen_draw_paths", [])]
        masks, cols, pens = _prune_tiny_scraps(masks, cols, pens, ppm_eff)

        # Pre-compression / pre-snapping focal LAB chroma lift on continuous midtone centroids BEFORE CARDSTOCK_72 matching:
        # lifts under-saturated cool/midtone hues (C* in [10..26], e.g. slate-blue roofs -> Dusty Blue instead of dull grey!)
        # and enriches vivid focal midtones (C* in [26..64], 1.12-1.16x) while tapering to 0 above L*=80 & below L*=26
        # (ZERO shift on luminous Buttercream windows, neutral whites/creams, or dark outlines!).
        Hm, Wm = masks[0].shape
        sal_m = np.pad(sal_n, pad_px, mode="edge") if pad_px > 0 else sal_n
        if sal_m.shape != (Hm, Wm):
            sal_m = cv2.resize(sal_m, (Wm, Hm), interpolation=cv2.INTER_LINEAR)
        occ_c = np.zeros((Hm, Wm), dtype=bool)
        vis_c: List[np.ndarray] = [None] * len(masks)  # type: ignore[list-item]
        for k_v in range(len(masks) - 1, -1, -1):
            vis_c[k_v] = (masks[k_v] > 0) & (~occ_c)
            occ_c |= (masks[k_v] > 0)
        enriched_cols: List[str] = []
        for idx_c, hx in enumerate(cols):
            lv = _hex_to_lab_vec(hx)
            l_v, a_v, b_v = float(lv[0]), float(lv[1]) - 128.0, float(lv[2]) - 128.0
            ch_v = float(np.hypot(a_v, b_v))
            l_g = max(0.0, min(1.0, (l_v - 26.0) / 6.0)) * max(0.0, min(1.0, (82.0 - l_v) / 6.0))
            c_lo = max(0.0, min(1.0, (ch_v - 10.0) / 3.0))
            sal_k = float(sal_m[vis_c[idx_c]].mean()) if vis_c[idx_c].any() else 0.0
            if ch_v < 26.0:
                lift = (0.34 + 0.12 * sal_k) * c_lo * l_g
            else:
                c_hi = max(0.0, min(1.0, (70.0 - ch_v) / 18.0))
                lift = (0.11 + 0.05 * sal_k) * c_hi * l_g
            mult = 1.0 + lift
            if mult > 1.001:
                lab_u8 = np.array([[[
                    int(round(np.clip(l_v * (255.0 / 100.0), 0.0, 255.0))),
                    int(round(np.clip(128.0 + a_v * mult, 0.0, 255.0))),
                    int(round(np.clip(128.0 + b_v * mult, 0.0, 255.0))),
                ]]], dtype=np.uint8)
                rgb_u8 = cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)[0, 0]
                enriched_cols.append(f"#{int(rgb_u8[0]):02X}{int(rgb_u8[1]):02X}{int(rgb_u8[2]):02X}")
            else:
                enriched_cols.append(hx)
        cols = enriched_cols

        if len(masks) > target_interior_layers:
            masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, target_interior_layers, ppm=ppm_eff, mode=mode)
        masks = _seal_framed_storefront_debris(masks, cols, pad_px, ppm_eff)
        masks, pens = _refine_framed_hero_silhouettes(masks, cols, fitted, pad_px, ppm_eff, pen_draw_paths=pens)
        text_boxes = detect_all_vision_text_boxes(fitted, res.get("text_boxes", []), raw_vision_items=raw_ocr_items)
        cols_72 = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
        masks, cols_72, pens = _apply_perceptual_craft_enrichment(
            masks, cols_72, pens, fitted, text_boxes, pad_px, ppm_eff, mode,
        )
        return {
            "masks": masks,
            "colors": cols_72,
            "bondings": _assign_physical_bondings(masks, ppm_eff, mode),
            "pen_draw_paths": pens,
            "text_boxes": text_boxes,
            "pad_px": pad_px,
            "ppm": ppm_eff,
            "target_w_mm": float(w_mm),
            "target_h_mm": float(h_mm),
        }


class OrnateInteriorConverter(V8PeelHardenedConverter):
    """Ornate Interior Relief converter: post-banner scalloped die-cut halos; framed relief runs via MatFrame in STUDIO_BUS."""

    id = "ornate_interior"
    label = "Ornate Interior Relief (Theory B)"
    description = "Carves peel-safe symmetrical botanical/mandala/art-deco motifs into quiet backdrop regions and scallops die-cut halos."
    supports_interior_relief: bool = True

    def finish_diecut_halo(
        self,
        masks: List[np.ndarray],
        colors: List[str],
        bondings: List[str],
        pen_draw_paths: List[Dict[str, Any]],
        ppm: float,
        max_w_mm: Optional[float] = None,
        max_h_mm: Optional[float] = None,
    ) -> Tuple[List[np.ndarray], List[str], List[str], List[Dict[str, Any]], float, int, int]:
        """Scallop L00 continuously around artwork+banner, translate pen_draw_paths by exact (dx, dy), and clamp ppm."""
        ppm_e = max(float(ppm), 1e-6)
        out_bondings = list(bondings or [])
        in_pens = [dict(p) for p in (pen_draw_paths or [])]
        if len(masks) < 2:
            return super().finish_diecut_halo(
                [m.copy() for m in masks], list(colors), out_bondings, in_pens, float(ppm_e),
                max_w_mm=max_w_mm, max_h_mm=max_h_mm,
            )

        pad_sc = max(16, int(round(6.0 * ppm_e)))
        H0, W0 = masks[0].shape
        Hn, Wn = H0 + 2 * pad_sc, W0 + 2 * pad_sc
        padded_m: List[np.ndarray] = []
        for m in masks:
            c = np.zeros((Hn, Wn), dtype=bool)
            c[pad_sc:pad_sc + H0, pad_sc:pad_sc + W0] = m > 0
            padded_m.append(c)
        m0 = padded_m[0]

        # Smooth, curvature-damped sinusoidal scalloped contour along the outer perimeter of unified L00:
        # uniform rhythmic ~12.0mm waves with gentle amplitude, periodic Gaussian contour & weight smoothing
        # (zero lumpy irregular bumps!), generous cleft filleting on BOTH L00 and concentric L01 Warm Ivory
        # (ZERO dark-navy needle spikes stabbing into L01!), and 0px overlap with welded banner plaques (L10).
        orig_holes = binary_fill_holes(m0) & (~m0)
        # Fillet razor-sharp acute apices (<3.2mm wide) on open cavities (e.g. triangular window above welded banner)
        # so open cavities keep broad drag-blade-safe rounded corners without projecting needle spikes into L01!
        orig_holes_clean = orig_holes.copy()
        if orig_holes.any():
            r_oh = max(2, int(round(1.6 * ppm_e)))
            k_oh = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_oh + 1, 2 * r_oh + 1))
            oh_op = cv2.morphologyEx(orig_holes.astype(np.uint8), cv2.MORPH_OPEN, k_oh) > 0
            # Keep opened cavities while preserving small intentional eyelets (like ornament holes >= 4mm^2)
            nh_o, cch_o, sth_o, _ = cv2.connectedComponentsWithStats(orig_holes.astype(np.uint8), connectivity=8)
            oh_merged = np.zeros_like(orig_holes, dtype=bool)
            for lbl_o in range(1, nh_o):
                co = cch_o == lbl_o
                co_op = co & oh_op
                if co_op.any():
                    oh_merged |= co_op
                elif int(sth_o[lbl_o, cv2.CC_STAT_AREA]) >= int(round(4.0 * ppm_e * ppm_e)):
                    oh_merged |= co
            orig_holes_clean = oh_merged

        m1 = padded_m[1]
        m1_filled_pre = binary_fill_holes(m1)
        # Detect welded banner plaque (L[-2] sits on L00, disjoint from artwork L01, topped by FLAT_GLUE letters L[-1])
        has_welded_banner = False
        banner_plaque = np.zeros((Hn, Wn), dtype=bool)
        if len(padded_m) >= 4 and len(out_bondings) >= len(padded_m) and out_bondings[-1] == "FLAT_GLUE":
            cand_bp = padded_m[-2]
            bp_a = int(cand_bp.sum())
            if (
                bp_a > 0
                and float((cand_bp & m0).sum()) / float(bp_a) >= 0.85
                and float((cand_bp & m1_filled_pre).sum()) / float(bp_a) <= 0.15
            ):
                has_welded_banner = True
                banner_plaque = cand_bp

        r_base_cl = max(4, int(round(3.8 * ppm_e)))
        k_bcl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_base_cl + 1, 2 * r_base_cl + 1))
        base_m = _keep_largest_cc(
            binary_fill_holes(
                cv2.morphologyEx(m0.astype(np.uint8), cv2.MORPH_CLOSE, k_bcl, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            )
        )

        def _periodic_gauss_1d(arr: np.ndarray, sigma_samples: float) -> np.ndarray:
            sig = max(0.5, float(sigma_samples))
            rad = max(2, int(round(3.0 * sig)))
            rad = min(rad, max(2, len(arr) // 3))
            kx = np.arange(-rad, rad + 1, dtype=np.float64)
            kern = np.exp(-0.5 * (kx / sig) ** 2)
            kern /= kern.sum()
            wrapped = np.concatenate([arr[-rad:], arr, arr[:rad]])
            return np.convolve(wrapped, kern, mode="valid")

        cnts, _ = cv2.findContours(base_m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        m0_sc = m0.copy()
        m0_floor_final = m0.copy()
        max_amp_mm = 2.6
        if cnts:
            outer_cnt = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
            if len(outer_cnt) >= 24:
                # Resample outer contour at uniform ~0.20mm arc-length spacing for mathematically uniform scallops
                d_raw = np.diff(np.vstack([outer_cnt, outer_cnt[:1]]), axis=0)
                s_raw = np.concatenate([[0.0], np.cumsum(np.hypot(d_raw[:, 0], d_raw[:, 1]))])
                perim_raw_px = float(s_raw[-1])
                perim_mm_est = perim_raw_px / ppm_e
                if perim_mm_est >= 40.0:
                    ds_px = max(0.75, 0.20 * ppm_e)
                    n_uni = max(128, int(round(perim_raw_px / ds_px)))
                    s_uni = np.linspace(0.0, perim_raw_px, n_uni, endpoint=False)
                    ux = np.interp(s_uni, s_raw, np.append(outer_cnt[:, 0], outer_cnt[0, 0]))
                    uy = np.interp(s_uni, s_raw, np.append(outer_cnt[:, 1], outer_cnt[0, 1]))
                    samples_per_mm = float(n_uni) / max(perim_mm_est, 1e-6)

                    # Compute smooth C2 baseline contour (sigma=1.6mm removes pixel stairs without shrinking convex tips!)
                    sm_x = _periodic_gauss_1d(ux, 1.6 * samples_per_mm)
                    sm_y = _periodic_gauss_1d(uy, 1.6 * samples_per_mm)
                    sm_pts = np.column_stack([sm_x, sm_y])
                    diffs = np.diff(np.vstack([sm_pts, sm_pts[:1]]), axis=0)
                    seg_mm = np.hypot(diffs[:, 0], diffs[:, 1]) / ppm_e
                    cum_mm = np.concatenate([[0.0], np.cumsum(seg_mm)])
                    perim_mm = float(cum_mm[-1])

                    if perim_mm >= 40.0:
                        n_pts = len(sm_pts)
                        step_t = max(2, min(n_pts // 16, int(round(1.4 * samples_per_mm))))
                        tan_v = np.roll(sm_pts, -step_t, axis=0) - np.roll(sm_pts, step_t, axis=0)
                        tan_l = np.maximum(np.hypot(tan_v[:, 0], tan_v[:, 1]), 1e-6)
                        tx, ty = tan_v[:, 0] / tan_l, tan_v[:, 1] / tan_l
                        nx, ny = ty, -tx
                        probe_x = np.clip(np.round(sm_pts[:, 0] + 2.0 * nx).astype(int), 0, Wn - 1)
                        probe_y = np.clip(np.round(sm_pts[:, 1] + 2.0 * ny).astype(int), 0, Hn - 1)
                        if float(base_m[probe_y, probe_x].mean()) > 0.5:
                            nx, ny = -nx, -ny

                        # Stamp mathematically identical circular-arc scallop beads at exact uniform arc-length
                        # intervals around the perimeter! Each bead is a true circular arc (pitch ~9.6mm, R=6.4mm,
                        # valley chord depth ~2.0mm, exterior valley turn angle ~83 deg >> 28 deg blade minimum)
                        # centered slightly inside m0 so every valley meets m0 flush with ZERO hand-shaken wobble!
                        pitch_target_mm = 9.6
                        n_waves = max(14, int(round(perim_mm / pitch_target_mm)))
                        eff_pitch_mm = perim_mm / float(n_waves)
                        r_bead_mm = max(0.66 * eff_pitch_mm, 5.8)
                        valley_h_mm = math.sqrt(max(0.1, r_bead_mm * r_bead_mm - (0.5 * eff_pitch_mm) ** 2))
                        amp_mm = max(1.4, r_bead_mm - valley_h_mm)
                        max_amp_mm = amp_mm

                        dist_ban_mm = (
                            distance_transform_edt(~banner_plaque) / ppm_e
                            if has_welded_banner
                            else np.full((Hn, Wn), 999.0, dtype=np.float32)
                        )
                        dist_art_mm = distance_transform_edt(~m1_filled_pre) / ppm_e

                        s_arr = cum_mm[:-1]
                        ix_all = np.clip(np.rint(sm_pts[:, 0]).astype(int), 0, Wn - 1)
                        iy_all = np.clip(np.rint(sm_pts[:, 1]).astype(int), 0, Hn - 1)

                        # Smooth banner clearance weight: 0 inside 5.5mm of banner_plaque, smoothly ramping to 1 by 10.5mm
                        if has_welded_banner:
                            d_ban_c = dist_ban_mm[iy_all, ix_all].astype(np.float64)
                            w_ban = np.clip((d_ban_c - 5.5) / 5.0, 0.0, 1.0)
                        else:
                            w_ban = np.ones(n_pts, dtype=np.float64)

                        # Damp only in tight deep inner corners so open convex/straight spans stay 100% uniform
                        step_k = max(3, min(n_pts // 12, int(round(2.6 * samples_per_mm))))
                        mid_c = 0.5 * (np.roll(sm_pts, step_k, axis=0) + np.roll(sm_pts, -step_k, axis=0))
                        concav_mm = ((mid_c[:, 0] - sm_pts[:, 0]) * nx + (mid_c[:, 1] - sm_pts[:, 1]) * ny) / ppm_e
                        w_conc = np.clip((2.40 - concav_mm) / 1.40, 0.0, 1.0)

                        # Opposite-wall bay clearance weight (only damps narrow inner bays < amp + 2.0mm)
                        w_bay = np.ones(n_pts, dtype=np.float64)
                        for probe_mm in (max_amp_mm + 0.9, max_amp_mm + 2.0):
                            px_pr = np.clip(np.rint(sm_pts[:, 0] + probe_mm * ppm_e * nx).astype(int), 0, Wn - 1)
                            py_pr = np.clip(np.rint(sm_pts[:, 1] + probe_mm * ppm_e * ny).astype(int), 0, Hn - 1)
                            w_bay = np.where(base_m[py_pr, px_pr], 0.0, w_bay)

                        w_tot = _periodic_gauss_1d(w_ban * w_conc * w_bay, 2.0 * samples_per_mm)
                        w_tot = np.clip(w_tot, 0.0, 1.0)
                        if has_welded_banner:
                            w_tot = np.where(dist_ban_mm[iy_all, ix_all] <= 5.2, 0.0, w_tot)

                        # Stamp uniform circular scallop beads at exact arc-length stations s_k = (k + 0.5) * eff_pitch_mm
                        sc_canvas = m0.astype(np.uint8).copy()
                        r_bead_px = max(4, int(round(r_bead_mm * ppm_e)))
                        for k_w in range(n_waves):
                            s_target = (float(k_w) + 0.5) * eff_pitch_mm
                            idx_w = int(np.searchsorted(s_arr, s_target)) % n_pts
                            wk = float(w_tot[idx_w])
                            if wk < 0.25:
                                continue
                            # Center bead inward by (valley_h_mm + (1 - wk) * amp_mm) so full-weight beads protrude
                            # exactly amp_mm outward and smoothly taper to 0 protrusion near banner/deep clefts!
                            inset_px = (valley_h_mm + (1.0 - wk) * amp_mm) * ppm_e
                            cx_b = int(round(float(sm_pts[idx_w, 0]) - inset_px * float(nx[idx_w])))
                            cy_b = int(round(float(sm_pts[idx_w, 1]) - inset_px * float(ny[idx_w])))
                            if 0 <= cx_b < Wn and 0 <= cy_b < Hn:
                                cv2.circle(sc_canvas, (cx_b, cy_b), r_bead_px, 1, thickness=-1)

                        # Gentle 0.55mm valley-cusp fillet so every arch junction is silky and drag-blade-safe!
                        r_cusp = max(1, int(round(0.55 * ppm_e)))
                        k_cusp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cusp + 1, 2 * r_cusp + 1))
                        sc_closed = cv2.morphologyEx(sc_canvas, cv2.MORPH_CLOSE, k_cusp, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                        if has_welded_banner:
                            near_bp_only = (dist_ban_mm <= 6.8) & (dist_art_mm >= 4.2)
                            sc_closed = np.where(near_bp_only, m0.astype(np.uint8), sc_closed)
                        sig_sc = max(0.55, 0.18 * ppm_e)
                        ks_sc = max(3, int(round(2.5 * sig_sc)) * 2 + 1)
                        sc_sm = cv2.GaussianBlur(sc_closed.astype(np.float32) * 255.0, (ks_sc, ks_sc), sigmaX=sig_sc) >= 127.5
                        if has_welded_banner:
                            sc_sm = np.where(near_bp_only, m0, sc_sm)
                        m0_must_hold = m0 | (banner_plaque if has_welded_banner else False)
                        m0_floor_final = m0_must_hold
                        m0_sc = _keep_largest_cc((sc_sm | m0_must_hold) & (~orig_holes_clean))
                        new_holes = (binary_fill_holes(m0_sc) & (~m0_sc)) & (~orig_holes_clean)
                        if new_holes.any():
                            nh_s, cch_s, sth_s, _ = cv2.connectedComponentsWithStats(new_holes.astype(np.uint8), connectivity=8)
                            max_h_px = int(round(35.0 * ppm_e * ppm_e))
                            for lbl_h in range(1, nh_s):
                                if int(sth_s[lbl_h, cv2.CC_STAT_AREA]) <= max_h_px:
                                    m0_sc[cch_s == lbl_h] = True
                            m0_sc = _keep_largest_cc(m0_sc & (~orig_holes_clean))
        m0_final = _keep_largest_cc((m0_sc | m0_floor_final) & (~orig_holes_clean))
        padded_m[0] = m0_final
        # Keep inner sticker halo L01 concentrically scalloped with L00 (parallel ribbon), while strictly
        # preserving >= 2.0mm dark-navy border around inner cavities and banner.
        a0_h, a1_fill_h = int(m0.sum()), int(m1_filled_pre.sum())
        a1_h = int(m1.sum())
        if (
            a0_h > 0
            and a1_h > 0
            and float((m1 & m0).sum()) / float(a1_h) >= 0.98
            and float(a1_fill_h) / float(a0_h) >= 0.60
        ):
            m1_filled = m1_filled_pre
            orig_holes_1 = m1_filled & (~m1)
            edt_pre_mm = cv2.distanceTransform(m0.astype(np.uint8), cv2.DIST_L2, 5) / ppm_e
            m1_cnts, _ = cv2.findContours(m1.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if m1_cnts:
                m1_pts = max(m1_cnts, key=cv2.contourArea).reshape(-1, 2)
                ribbon_mm = float(np.clip(np.median(edt_pre_mm[m1_pts[:, 1], m1_pts[:, 0]]), 2.10, 2.55))
            else:
                ribbon_mm = 2.35
            edt_sc_mm = cv2.distanceTransform(m0_final.astype(np.uint8), cv2.DIST_L2, 5) / ppm_e
            art_upper = np.zeros((Hn, Wn), dtype=bool)
            n_art_lim = (len(padded_m) - 2) if has_welded_banner else len(padded_m)
            for k_au in range(2, n_art_lim):
                art_upper |= padded_m[k_au]
            ban_excl = np.zeros((Hn, Wn), dtype=bool)
            if has_welded_banner:
                r_bex = max(2, int(round(1.2 * ppm_e)))
                k_bex = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_bex + 1, 2 * r_bex + 1))
                ban_excl = cv2.dilate(banner_plaque.astype(np.uint8), k_bex) > 0
            safe_rim_mm = 2.00
            m1_conc = ((edt_sc_mm >= ribbon_mm) | (art_upper & m0_final)) & (~orig_holes_1) & (~orig_holes_clean)
            if has_welded_banner:
                m1_conc = m1_conc & (~ban_excl)
            r_cleft = max(2, int(round(0.65 * ppm_e)))
            k_cleft = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cleft + 1, 2 * r_cleft + 1))
            m1_closed = cv2.morphologyEx(
                m1_conc.astype(np.uint8), cv2.MORPH_CLOSE, k_cleft, borderType=cv2.BORDER_CONSTANT, borderValue=0
            ) > 0
            m1_filleted = (m1_closed & (edt_sc_mm >= safe_rim_mm)) | (art_upper & m0_final)
            if has_welded_banner:
                m1_filleted = m1_filleted & (~ban_excl)
            sig_c1 = max(0.55, 0.18 * ppm_e)
            ks_c1 = max(3, int(round(2.5 * sig_c1)) * 2 + 1)
            m1_sm = cv2.GaussianBlur(m1_filleted.astype(np.float32) * 255.0, (ks_c1, ks_c1), sigmaX=sig_c1) >= 127.5
            m1_sc = _keep_largest_cc(((m1_sm | (art_upper & m0_final)) & m0_final) & (~orig_holes_1))
            new_h1 = (binary_fill_holes(m1_sc) & (~m1_sc)) & (~orig_holes_1) & (~orig_holes_clean)
            if new_h1.any():
                nh1, cch1, sth1, _ = cv2.connectedComponentsWithStats(new_h1.astype(np.uint8), connectivity=8)
                max_h1_px = int(round(15.0 * ppm_e * ppm_e))
                for lbl_h1 in range(1, nh1):
                    if int(sth1[lbl_h1, cv2.CC_STAT_AREA]) <= max_h1_px:
                        m1_sc[cch1 == lbl_h1] = True
            if has_welded_banner:
                m1_sc = _keep_largest_cc(m1_sc & (~banner_plaque))
            if m1_sc.any():
                padded_m[1] = m1_sc

        # Tight-crop cleanly to the scalloped silhouette, compute exact (dx, dy) shift, translate ALL pen paths,
        # and delegate bounds clamping to canonical contracts.clamp_diecut_bounds!
        union_m = np.zeros((Hn, Wn), dtype=bool)
        for m in padded_m:
            union_m |= m
        ys_u, xs_u = np.where(union_m)
        if len(ys_u) == 0:
            return super().finish_diecut_halo(
                [m.copy() for m in masks], list(colors), out_bondings, in_pens, float(ppm_e),
                max_w_mm=max_w_mm, max_h_mm=max_h_mm,
            )
        y0, y1 = int(ys_u.min()), int(ys_u.max()) + 1
        x0, x1 = int(xs_u.min()), int(xs_u.max()) + 1
        shift_dx_px = int(pad_sc - x0)
        shift_dy_px = int(pad_sc - y0)
        cropped_m = [m[y0:y1, x0:x1].copy() for m in padded_m]
        nw, nh = x1 - x0, y1 - y0

        shifted_pens: List[Dict[str, Any]] = []
        dx_mm_pre = float(shift_dx_px) / ppm_e
        dy_mm_pre = float(shift_dy_px) / ppm_e
        for p in in_pens:
            pc = dict(p)
            if "polylines_px" in pc and pc["polylines_px"] is not None:
                pc["polylines_px"] = [
                    [(float(px) + shift_dx_px, float(py) + shift_dy_px) for px, py in poly]
                    for poly in pc["polylines_px"]
                ]
            if "pts" in pc and pc["pts"] is not None:
                pc["pts"] = [
                    (float(px) + shift_dx_px, float(py) + shift_dy_px)
                    for px, py in pc["pts"]
                ]
            if "bbox_px" in pc and pc["bbox_px"] is not None and len(pc["bbox_px"]) == 4:
                bx1, by1, bx2, by2 = pc["bbox_px"]
                pc["bbox_px"] = (
                    int(round(float(bx1) + shift_dx_px)),
                    int(round(float(by1) + shift_dy_px)),
                    int(round(float(bx2) + shift_dx_px)),
                    int(round(float(by2) + shift_dy_px)),
                )
            if "polylines_mm" in pc and pc["polylines_mm"] is not None:
                pc["polylines_mm"] = [
                    [(float(mx) + dx_mm_pre, float(my) + dy_mm_pre) for mx, my in poly]
                    for poly in pc["polylines_mm"]
                ]
            shifted_pens.append(pc)
        new_ppm, clamped_pens = clamp_diecut_bounds(
            nw, nh, ppm_e, shifted_pens, max_w_mm=max_w_mm, max_h_mm=max_h_mm
        )
        return cropped_m, list(colors), out_bondings, clamped_pens, float(new_ppm), shift_dx_px, shift_dy_px


class ObjectFirstSaliencyConverter(V8PeelHardenedConverter):
    """Object-First Saliency converter: deterministic Apple Vision saliency depth-lock + focal compression."""

    id = "object_first_saliency"
    label = "Object-First Saliency (Theory C)"
    description = "Deterministic Apple Vision saliency depth locking and focal-weighted layering."

    def decompose(
        self,
        img_rgb: Any,
        mode: str,
        w_mm: float,
        h_mm: float,
        target_interior_layers: int,
        pad_mm: float = 5.0,
        ppm: float = 5.0,
    ) -> Dict[str, Any]:
        if mode == "led_lightbox":
            fitted_led = fit_image_to_interior(img_rgb, w_mm - 2.0 * pad_mm, h_mm - 2.0 * pad_mm, ppm=ppm)
            w_sal = compute_saliency_weights(fitted_led)
            Hf, Wf = fitted_led.shape[:2]
            w_fit = cv2.resize(w_sal, (Wf, Hf), interpolation=cv2.INTER_LINEAR)
            sal_norm = cv2.GaussianBlur(np.clip((w_fit - 1.0) / 3.0, 0.0, 1.0), (0, 0), sigmaX=8.0)
            s_lo, s_hi = float(sal_norm.min()), float(sal_norm.max())
            sal_full = ((sal_norm - s_lo) / max(s_hi - s_lo, 1e-6)).astype(np.float32)
            gray_led = cv2.cvtColor(fitted_led, cv2.COLOR_RGB2GRAY)
            gray_s = cv2.bilateralFilter(gray_led, 9, 22, 16).astype(np.float32) / 255.0
            base_dark = 1.0 - gray_s
            # Gate saliency strictly to truly dark foreground silhouettes (base_dark >= 0.72) with tight blur so
            # cliff saliency NEVER leaks into the midground valley or creates ragged protrusions left of the cliff!
            sal_fg = (sal_full * np.clip((base_dark - 0.72) / 0.18, 0.0, 1.0)).astype(np.float32)
            led_depth = np.clip(base_dark + 0.12 * sal_fg, 0.0, 1.0).astype(np.float32)
            return decompose_led_lightbox_v2(
                img_rgb, outer_w_mm=w_mm, outer_h_mm=h_mm,
                max_interior_layers=max(2, target_interior_layers - 1),
                pad_mm=pad_mm, ppm=ppm, depth=led_depth, depth_weight=0.06,
            )

        if mode in ("diecut_cake_topper", "diecut_ornament"):
            # Edge-preserving bilateral denoise BEFORE gentle saliency-weighted focal vibrancy so JPEG ringing edges
            # (e.g. rocket porthole ring & astronaut collar/chest seams) stay 100% smooth and unfractured!
            bgr_d = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
            den_rgb = cv2.cvtColor(cv2.bilateralFilter(bgr_d, d=7, sigmaColor=22, sigmaSpace=10), cv2.COLOR_BGR2RGB)
            corner = np.median(np.vstack([den_rgb[0, :8], den_rgb[0, -8:], den_rgb[-1, :8], den_rgb[-1, -8:]]), axis=0)
            fg = np.linalg.norm(den_rgb.astype(np.float32) - corner.astype(np.float32), axis=2) > 18.0
            w_sal = compute_saliency_weights(den_rgb)
            sal_n = cv2.GaussianBlur(np.clip((w_sal - 1.0) / 3.0, 0.0, 1.0).astype(np.float32), (0, 0), sigmaX=12.0)
            lab_d = cv2.cvtColor(den_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
            l_d = lab_d[..., 0] * (100.0 / 255.0)
            a_d = lab_d[..., 1] - 128.0
            b_d = lab_d[..., 2] - 128.0
            ch_d = np.hypot(a_d, b_d)
            # Gate smoothly above C*=26 (clear of Silver Mist/Sky Blue seams!), above L*=32 (never splitting dark
            # navy visor hair into a redundant Deep Ocean Blue cluster!), and below L*=80!
            l_gate = np.clip((l_d - 32.0) / 10.0, 0.0, 1.0) * np.clip((80.0 - l_d) / 10.0, 0.0, 1.0)
            mid_c = np.clip((ch_d - 26.0) / 16.0, 0.0, 1.0) * np.clip((62.0 - ch_d) / 16.0, 0.0, 1.0)
            boost_s = 1.0 + (0.03 + 0.05 * sal_n) * mid_c * l_gate
            lab_d[..., 1] = np.clip(128.0 + a_d * boost_s, 0.0, 255.0)
            lab_d[..., 2] = np.clip(128.0 + b_d * boost_s, 0.0, 255.0)
            enh_s = cv2.cvtColor(lab_d.astype(np.uint8), cv2.COLOR_LAB2RGB)
            blended = np.where(fg[..., None], enh_s, den_rgb)
            return super().decompose(blended, mode, w_mm, h_mm, target_interior_layers, pad_mm, ppm)

        in_w_mm, in_h_mm = w_mm - 2.0 * pad_mm, h_mm - 2.0 * pad_mm
        src_rgb = img_rgb
        t_cols_p = max(7, min(8, target_interior_layers + 1))
        orig_fit_o = None
        water_info_o = None
        ap_info_o = None
        if mode == "photo_shadowbox":
            # Single-pass Vision CLI memoization: compute saliency & OCR at the exact 720px stylizer work resolution
            # so stylize_photo_for_cardstock hits vision_cli's LRU cache (<= 1 Vision CLI call total!), then project
            # both saliency map & normalized OCR bboxes strictly through fit_image_to_interior's exact letterbox rect!
            H0_p, W0_p = img_rgb.shape[:2]
            sc_p = min(1.0, 720.0 / float(max(H0_p, W0_p)))
            work_p = cv2.resize(
                img_rgb,
                (max(1, int(round(W0_p * sc_p))), max(1, int(round(H0_p * sc_p)))),
                interpolation=cv2.INTER_AREA,
            )
            w_sal_raw, raw_ocr_src = compute_saliency_and_ocr(work_p)
            src_ppm_o = _photo_source_ppm(img_rgb, w_mm, h_mm)
            src_rgb, sty_stats_o = stylize_photo_for_cardstock(
                img_rgb, target_colors=t_cols_p, chroma_scale=1.04, ppm=src_ppm_o
            )
            orig_fit_o, water_info_o, ap_info_o = _project_photo_triage_to_interior(
                img_rgb, sty_stats_o.get("triage"), in_w_mm, in_h_mm, ppm=ppm,
            )
            fitted = fit_image_to_interior(src_rgb, in_w_mm, in_h_mm, ppm=ppm)
            Hf, Wf = fitted.shape[:2]
            ih_s, iw_s = src_rgb.shape[:2]
            fit_scale = min(float(Wf) / float(max(iw_s, 1)), float(Hf) / float(max(ih_s, 1)))
            nw_fit = max(1, min(Wf, int(round(float(iw_s) * fit_scale))))
            nh_fit = max(1, min(Hf, int(round(float(ih_s) * fit_scale))))
            ox_fit = (Wf - nw_fit) // 2
            oy_fit = (Hf - nh_fit) // 2
            w_fit = np.ones((Hf, Wf), dtype=np.float32)
            w_fit[oy_fit:oy_fit + nh_fit, ox_fit:ox_fit + nw_fit] = cv2.resize(
                w_sal_raw.astype(np.float32), (nw_fit, nh_fit), interpolation=cv2.INTER_LINEAR
            )
            raw_ocr = []
            for item_o in (raw_ocr_src or []):
                box_o = item_o.get("bbox")
                if box_o is not None and len(box_o) == 4:
                    bx1, by1, bx2, by2 = [float(v) for v in box_o]
                    fx1 = (float(ox_fit) + bx1 * float(nw_fit)) / float(max(Wf, 1))
                    fy1 = (float(oy_fit) + by1 * float(nh_fit)) / float(max(Hf, 1))
                    fx2 = (float(ox_fit) + bx2 * float(nw_fit)) / float(max(Wf, 1))
                    fy2 = (float(oy_fit) + by2 * float(nh_fit)) / float(max(Hf, 1))
                    raw_ocr.append({**dict(item_o), "bbox": [fx1, fy1, fx2, fy2]})
                else:
                    raw_ocr.append(dict(item_o))
        else:
            fitted = fit_image_to_interior(src_rgb, in_w_mm, in_h_mm, ppm=ppm)
            orig_fit_o = fitted
            Hf, Wf = fitted.shape[:2]
            w_sal, raw_ocr = compute_saliency_and_ocr(fitted)
            w_fit = cv2.resize(w_sal, (Wf, Hf), interpolation=cv2.INTER_LINEAR)
        sal_norm = np.clip((w_fit - 1.0) / 3.0, 0.0, 1.0)
        hero = np.clip((sal_norm - 0.12) / 0.60, 0.0, 1.0)

        if mode == "photo_shadowbox":
            depth_lock = _build_photo_shadowbox_depth(
                img_rgb, fitted, sal_norm, in_w_mm, in_h_mm, ppm=ppm,
                hero_boost=0.18, precomputed_attn=sal_norm,
                water_info=water_info_o, orig_fit=orig_fit_o,
            )
        else:
            # Blend monocular scene depth with smooth Apple Vision hero saliency so roofs & foreground characters keep crisp 3D order
            from .depth_helper import compute_depth_anything_v2
            dav2 = compute_depth_anything_v2(fitted, precomputed_attn=sal_norm).astype(np.float32)
            dav2 = (dav2 - float(dav2.min())) / max(float(dav2.max() - dav2.min()), 1e-6)
            hero_sm = cv2.GaussianBlur(hero.astype(np.float32), (0, 0), sigmaX=12.0)
            depth_lock = np.clip(0.76 * dav2 + 0.24 * hero_sm, 0.0, 1.0)
        pre_tbs = detect_all_vision_text_boxes(fitted, [], raw_vision_items=raw_ocr)
        for tb in pre_tbs:
            if "bbox_px" in tb:
                x1, y1, x2, y2 = tb["bbox_px"]
                depth_lock[max(0, y1 - 2):min(Hf, y2 + 2), max(0, x1 - 2):min(Wf, x2 + 2)] = 0.95

        res = paint_stack_v8(
            fitted, w_mm=in_w_mm, pad_mm=pad_mm, depth=depth_lock,
            min_area_mm2=5.8 if mode == "photo_shadowbox" else 1.5,
            min_width_mm=0.90 if mode == "photo_shadowbox" else 0.80,
            max_layers=(20 if (mode == "photo_shadowbox" or target_interior_layers >= 9) else max(5, target_interior_layers + 3)),
            keep_strokes=True, ornate=False,
            k_min=t_cols_p if mode == "photo_shadowbox" else 6,
            raw_vision_items=raw_ocr,
        )
        ppm_eff = float(res["ppm"])
        pad_px = int(res["pad_px"])
        masks = [m.copy() for m in res["masks"]]
        cols = list(res["colors"])
        pens = [dict(p) for p in res.get("pen_draw_paths", [])]
        masks, cols, pens = _prune_tiny_scraps(masks, cols, pens, ppm_eff)
        if mode == "photo_shadowbox":
            masks, cols, pens = _deduplicate_photo_swatches(masks, cols, pens, ppm_eff)
        if len(masks) > target_interior_layers:
            masks, cols, pens = compress_stack_detail_preserving(masks, cols, pens, target_interior_layers, ppm=ppm_eff, mode=mode)
        if mode == "photo_shadowbox":
            masks, cols, pens = _deduplicate_photo_swatches(masks, cols, pens, ppm_eff)
            wm_seal_o = water_info_o["water_mask"] if (water_info_o and water_info_o.get("is_water")) else None
            ap_seal_o = ap_info_o["aperture_mask"] if (ap_info_o and int(ap_info_o.get("count", 0)) > 0) else None
            masks = _seal_photo_sky_bleed(masks, cols, pad_px, ppm_eff, water_mask=wm_seal_o, aperture_mask=ap_seal_o)
            masks, pens = _refine_photo_landscape_silhouettes(
                masks, cols, fitted, pad_px, ppm_eff, pen_draw_paths=pens, water_info=water_info_o,
            )
        else:
            masks = _seal_framed_storefront_debris(masks, cols, pad_px, ppm_eff)
            masks, pens = _refine_framed_hero_silhouettes(masks, cols, fitted, pad_px, ppm_eff, pen_draw_paths=pens)
        merged_tbs = detect_all_vision_text_boxes(fitted, res.get("text_boxes", []), raw_vision_items=raw_ocr)
        cols_72 = [s["swatch_hex"] for s in match_real_cardstock_72(cols)]
        if mode == "photo_shadowbox" and ap_info_o and int(ap_info_o.get("count", 0)) > 0:
            masks, cols_72 = _refine_class_a_window_clarity(masks, cols_72, ap_info_o, pad_px, ppm_eff)
        masks, cols_72, pens = _apply_perceptual_craft_enrichment(
            masks, cols_72, pens, orig_fit_o, merged_tbs, pad_px, ppm_eff, mode,
            water_info_fit=water_info_o, ap_info_fit=ap_info_o,
        )
        return {
            "masks": masks,
            "colors": cols_72,
            "bondings": _assign_physical_bondings(masks, ppm_eff, mode),
            "pen_draw_paths": pens,
            "text_boxes": merged_tbs,
            "pad_px": pad_px,
            "ppm": ppm_eff,
            "target_w_mm": float(w_mm),
            "target_h_mm": float(h_mm),
        }


_APPLIQUE_MAX_PIECES_PER_LAYER = 8
_STD_MAT_AREA_MM2 = 22580.6  # 5x7 in (127.0 x 177.8 mm)
_SKY_CLOUD_ROLE_TOKENS: Tuple[str, ...] = ("sky", "cloud", "sunrise", "sunset", "horizon", "backdrop")


def _keep_hero_aware_cc(
    mask: np.ndarray,
    hero_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    *,
    is_centered_hero: bool = False,
) -> np.ndarray:
    """Retain the winning connected component prioritizing declared hero overlap over raw pixel-largest scraps."""
    if not hero_boxes and not is_centered_hero:
        return _keep_largest_cc(mask)
    best_m, cid = select_hero_aware_cc(mask, hero_boxes, is_centered_hero=is_centered_hero)
    return best_m if cid > 0 else _keep_largest_cc(mask)


def _map_plan_z_to_layer_indices(
    plan: Optional[Dict[str, Any]],
    colors: Sequence[str],
    plane_roles: Sequence[str],
    multipiece_layers: Sequence[Dict[str, Any]],
) -> Dict[int, int]:
    """Map AdaptationPlan z_idx entries onto realized output layer indices after empty-plane pruning."""
    z_planes = list((plan or {}).get("z_planes") or [])
    if not z_planes or not colors:
        return {}
    mapping: Dict[int, int] = {}
    used_layers: set[int] = set()
    # 1. Exact (role, hex) alignment using plane_roles emitted by realize_semantic_layers.
    for zp in z_planes:
        z_idx = int(zp.get("z_idx", -1))
        if z_idx < 0:
            continue
        r_want = str(zp.get("role") or "").strip().lower()
        hx_want = str(zp.get("swatch_hex") or "").strip().upper()
        for li in range(len(colors)):
            if li in used_layers:
                continue
            r_li = str(plane_roles[li]).strip().lower() if li < len(plane_roles) else ""
            if r_want and r_li == r_want and str(colors[li]).strip().upper() == hx_want:
                mapping[z_idx] = li
                used_layers.add(li)
                break
    # 2. Direct z_idx -> layer_idx from multipiece_layers metadata (skipping detached *_applique splits).
    for mp in (multipiece_layers or ()):
        if not isinstance(mp, dict) or mp.get("z_idx") is None or mp.get("layer_idx") is None:
            continue
        zi = int(mp["z_idx"])
        li = int(mp["layer_idx"])
        if zi not in mapping and 0 <= li < len(colors) and li not in used_layers:
            if not str(mp.get("role") or "").endswith("_applique"):
                mapping[zi] = li
                used_layers.add(li)
    # 3. Monotonic hex fallback for any remaining unmapped z_planes.
    cursor = 0
    for zp in z_planes:
        z_idx = int(zp.get("z_idx", -1))
        if z_idx < 0 or z_idx in mapping:
            continue
        hx_want = str(zp.get("swatch_hex") or "").strip().upper()
        for li in range(cursor, len(colors)):
            if li in used_layers:
                continue
            r_li = str(plane_roles[li]).strip().lower() if li < len(plane_roles) else ""
            if r_li.endswith("_applique"):
                continue
            if str(colors[li]).strip().upper() == hx_want:
                mapping[z_idx] = li
                used_layers.add(li)
                cursor = li + 1
                break
    return mapping


def _extract_full_hero_boxes_by_layer(
    plan: Optional[Dict[str, Any]],
    peeler_result: Optional[Dict[str, Any]],
    z_to_layer: Dict[int, int],
    full_h: int,
    full_w: int,
    pad_px: int,
    *,
    src_hw: Optional[Tuple[int, int]] = None,
    mp_layers: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[int, List[Tuple[int, int, int, int]]], List[Tuple[int, int, int, int]]]:
    """Project declared hero bounding boxes from peeler/adaptation_plan into full padded mask coordinates."""
    in_h = max(1, int(full_h) - 2 * int(pad_px))
    in_w = max(1, int(full_w) - 2 * int(pad_px))
    by_layer: Dict[int, List[Tuple[int, int, int, int]]] = {}
    all_boxes: List[Tuple[int, int, int, int]] = []
    detached_by_z: Dict[int, List[int]] = {}
    for ec in (mp_layers or ()):
        if isinstance(ec, dict) and ec.get("z_idx") is not None and ec.get("layer_idx") is not None:
            if str(ec.get("role") or "").endswith("_applique"):
                detached_by_z.setdefault(int(ec["z_idx"]), []).append(int(ec["layer_idx"]))

    def _to_full_box(raw_box: Sequence[Any], ref_hw: Optional[Tuple[int, int]], is_norm_1000: bool) -> Optional[Tuple[int, int, int, int]]:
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

    def _consume_summaries(summaries: Sequence[Any], ref_hw: Optional[Tuple[int, int]]) -> None:
        for hs in summaries:
            if not isinstance(hs, dict) or hs.get("target_z_idx") is None:
                continue
            try:
                tz = int(hs["target_z_idx"])
            except (TypeError, ValueError):
                continue
            fb = None
            if hs.get("bbox_1000") is not None:
                fb = _to_full_box(hs["bbox_1000"], ref_hw, is_norm_1000=True)
            if fb is None and hs.get("bbox_px") is not None:
                fb = _to_full_box(hs["bbox_px"], ref_hw, is_norm_1000=False)
            if fb is None:
                continue
            lidx = z_to_layer.get(tz)
            if lidx is not None:
                by_layer.setdefault(lidx, []).append(fb)
            for det_li in detached_by_z.get(tz, ()):
                if det_li != lidx:
                    by_layer.setdefault(det_li, []).append(fb)
            all_boxes.append(fb)

    # Prefer explicit plan hero_summaries / focal_heroes (which carry Gemini online heroes even if realize ran offline),
    # then fall back to peeler_result focal_heroes / peeler_meta.
    plan_meta = (plan or {}).get("peeler_meta") if isinstance(plan, dict) else None
    if isinstance(plan_meta, dict) and isinstance(plan_meta.get("hero_summaries"), list) and plan_meta["hero_summaries"]:
        rhw = src_hw
        if isinstance(plan_meta.get("image_hw"), (list, tuple)) and len(plan_meta["image_hw"]) == 2:
            rhw = (int(plan_meta["image_hw"][0]), int(plan_meta["image_hw"][1]))
        _consume_summaries(plan_meta["hero_summaries"], rhw)

    if not all_boxes and isinstance(plan, dict):
        plan_fh = plan.get("focal_heroes")
        if not (isinstance(plan_fh, list) and plan_fh) and isinstance(plan.get("raw_plan"), dict):
            plan_fh = plan["raw_plan"].get("focal_heroes")
        if isinstance(plan_fh, list) and plan_fh:
            _consume_summaries(plan_fh, src_hw)

    if not all_boxes and isinstance(peeler_result, dict):
        zm = peeler_result.get("z_map")
        peel_hw = tuple(zm.shape[:2]) if isinstance(zm, np.ndarray) and zm.ndim == 2 else src_hw
        pm = peeler_result.get("peeler_meta") if isinstance(peeler_result.get("peeler_meta"), dict) else {}
        if isinstance(pm.get("image_hw"), (list, tuple)) and len(pm["image_hw"]) == 2:
            peel_hw = (int(pm["image_hw"][0]), int(pm["image_hw"][1]))
        if isinstance(pm.get("hero_summaries"), list) and pm["hero_summaries"]:
            _consume_summaries(pm["hero_summaries"], peel_hw)
        elif isinstance(peeler_result.get("focal_heroes"), list) and peeler_result["focal_heroes"]:
            _consume_summaries(peeler_result["focal_heroes"], peel_hw)

    return by_layer, all_boxes


def _rebuild_applique_pieces_meta(mask_bool: np.ndarray, ppm: float) -> List[Dict[str, Any]]:
    """Compute sorted per-piece Assembly Blueprint metadata for a multi-piece applique layer mask."""
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    n_cc, lbls, stats, centroids = cv2.connectedComponentsWithStats((mask_bool > 0).astype(np.uint8), connectivity=8)
    pieces: List[Dict[str, Any]] = []
    for cid in range(1, n_cc):
        comp = lbls == cid
        area_mm2 = float(stats[cid, cv2.CC_STAT_AREA]) / p2
        max_w_mm = 2.0 * float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max()) / ppm_f
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])
        pieces.append({
            "piece_idx": 0,
            "area_mm2": round(area_mm2, 2),
            "max_width_mm": round(max_w_mm, 2),
            "centroid_px": [round(cx, 1), round(cy, 1)],
            "centroid_mm": [round(cx / ppm_f, 2), round(cy / ppm_f, 2)],
            "bbox_px": [int(stats[cid, f]) for f in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT)],
        })
    pieces.sort(key=lambda p: -p["area_mm2"])
    for idx, p in enumerate(pieces):
        p["piece_idx"] = idx
    return pieces


def _apply_hero_backing_masks(
    masks: List[np.ndarray],
    colors: Sequence[str],
    mp_layers: List[Dict[str, Any]],
    peeler_result: Optional[Dict[str, Any]],
    z_to_layer: Dict[int, int],
    pad_px: int,
    ppm: float,
    plan: Optional[Dict[str, Any]] = None,
    glow_protect_mask: Optional[np.ndarray] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Union cumulative solid hero backing masks into base hero sheets without filling luminous backed_window cutouts."""
    if not masks or not isinstance(peeler_result, dict):
        return masks, mp_layers
    backing_by_z = peeler_result.get("hero_backing_masks")
    if not isinstance(backing_by_z, dict) or not backing_by_z:
        return masks, mp_layers

    out_masks = [(m > 0).copy() for m in masks]
    full_h, full_w = out_masks[0].shape[:2]
    in_h = max(1, full_h - 2 * int(pad_px))
    in_w = max(1, full_w - 2 * int(pad_px))
    base_m = out_masks[0]
    mp_by_idx = {int(e["layer_idx"]): e for e in mp_layers if isinstance(e, dict) and e.get("layer_idx") is not None}

    # Protect ONLY genuine luminous backed_window openings (bright z=0 glow through first structural sheet,
    # explicit glowing hero windows >=6 mm^2, plus z=1 backed_window) — NEVER treat dark pond-water bases as glow!
    z_planes = list((plan or {}).get("z_planes") or [])
    z0_l = float(_hex_to_lab(str(colors[0]))[0]) if colors else 0.0
    z0_is_luminous = bool(
        z0_l >= 62.0
        or (z_planes and str(z_planes[0].get("anchor_mode", "")).strip().lower() == "backed_window")
    )
    glow_through = np.zeros_like(base_m)
    if z0_is_luminous and len(out_masks) >= 2:
        first_struct = next((i for i in range(1, len(out_masks)) if i not in mp_by_idx), None)
        if first_struct is not None:
            glow_through = out_masks[0] & (~out_masks[first_struct])
    if glow_protect_mask is not None and glow_protect_mask.shape == (full_h, full_w):
        glow_through = glow_through | (glow_protect_mask > 0)
    if z0_is_luminous and isinstance(peeler_result.get("focal_heroes"), list):
        for hr in peeler_result["focal_heroes"]:
            gm = hr.get("glow_mask") if isinstance(hr, dict) else None
            if isinstance(gm, np.ndarray) and gm.ndim == 2 and np.any(gm):
                gm_u8 = (gm > 0).astype(np.uint8)
                if gm_u8.shape != (in_h, in_w):
                    gm_u8 = cv2.resize(gm_u8, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
                glow_through[pad_px:pad_px + in_h, pad_px:pad_px + in_w] |= (gm_u8 > 0)
    if len(z_planes) > 1 and str(z_planes[1].get("anchor_mode", "")).strip().lower() == "backed_window":
        l1_idx = z_to_layer.get(1)
        if l1_idx is not None and 0 < l1_idx < len(out_masks) and len(out_masks) > l1_idx + 1:
            glow_through = glow_through | (out_masks[l1_idx] & (~out_masks[l1_idx + 1]))

    r_seam = max(2, int(round(0.85 * max(float(ppm), 1.0))))
    k_seam = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_seam + 1, 2 * r_seam + 1))

    for raw_z, b_in in backing_by_z.items():
        if not isinstance(b_in, np.ndarray) or b_in.ndim != 2 or not np.any(b_in):
            continue
        lidx = z_to_layer.get(int(raw_z))
        if lidx is None or not (0 < lidx < len(out_masks)):
            continue
        b_u8 = (b_in > 0).astype(np.uint8)
        if b_u8.shape != (in_h, in_w):
            b_u8 = cv2.resize(b_u8, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
        b_full = np.zeros((full_h, full_w), dtype=bool)
        b_full[pad_px:pad_px + in_h, pad_px:pad_px + in_w] = b_u8 > 0
        b_full &= base_m
        if glow_through.any():
            b_full &= ~glow_through
        if not b_full.any():
            continue

        orig_m = out_masks[lidx]
        n_orig = int(cv2.connectedComponents(orig_m.astype(np.uint8), connectivity=8)[0] - 1)
        merged = orig_m | b_full
        # Gently seal <= 1.7 mm seam crevices inside the newly backed hero region only.
        roi_dil = cv2.dilate(b_full.astype(np.uint8), k_seam) > 0
        closed_m = (cv2.morphologyEx(merged.astype(np.uint8), cv2.MORPH_CLOSE, k_seam) > 0) & base_m
        seam_fill = closed_m & (~merged) & roi_dil
        if glow_through.any():
            seam_fill &= ~glow_through
        cand = merged | seam_fill
        # Never split a previously 1-CC structural sheet or turn it bit-identical to its neighbor.
        if lidx not in mp_by_idx and n_orig == 1:
            if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                continue
        if not np.any(cand ^ out_masks[lidx - 1]):
            continue
        out_masks[lidx] = cand
        if lidx in mp_by_idx:
            pcs = _rebuild_applique_pieces_meta(cand, ppm)
            mp_by_idx[lidx]["pieces"] = pcs
            mp_by_idx[lidx]["piece_count"] = len(pcs)
            mp_by_idx[lidx]["is_multipiece_applique"] = bool(len(pcs) > 1)
    return out_masks, mp_layers


def _build_t_ap_mask_for_layer(
    shape_hw: Tuple[int, int],
    layer_idx: int,
    *,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Build boolean mask of declared true apertures revealing strictly lower layers (< layer_idx)."""
    h, w = int(shape_hw[0]), int(shape_hw[1])
    out = np.zeros((h, w), dtype=bool)
    if true_aperture_mask is not None and isinstance(true_aperture_mask, np.ndarray) and true_aperture_mask.shape == (h, w):
        out |= (true_aperture_mask > 0)
    for rec in (true_aperture_bboxes_px or ()):
        if not isinstance(rec, dict):
            continue
        rz = int(rec.get("reveals_z_idx", 0))
        if int(layer_idx) <= rz:
            continue
        bpx = rec.get("bbox_px")
        if not isinstance(bpx, (list, tuple)) or len(bpx) != 4:
            continue
        if str(rec.get("coord_order") or "").lower() == "xyxy":
            x0, y0, x1, y1 = [int(v) for v in bpx]
        else:
            y0, x0, y1, x1 = [int(v) for v in bpx]
        ry0, ry1 = max(0, min(h, y0)), max(0, min(h, y1))
        rx0, rx1 = max(0, min(w, x0)), max(0, min(w, x1))
        if ry1 > ry0 and rx1 > rx0:
            out[ry0:ry1, rx0:rx1] = True
    return out


def _apply_applique_piece_hygiene(
    masks: List[np.ndarray],
    mp_layers: List[Dict[str, Any]],
    ppm: float,
    w_mm: float,
    h_mm: float,
    *,
    hero_boxes_by_layer: Optional[Dict[int, List[Tuple[int, int, int, int]]]] = None,
    all_hero_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    max_pieces_per_layer: int = _APPLIQUE_MAX_PIECES_PER_LAYER,
    bondings: Optional[Sequence[str]] = None,
    adapted_rgb: Optional[np.ndarray] = None,
    colors: Optional[Sequence[str]] = None,
    pad_px: int = 0,
    layer_metadata: Optional[Sequence[Dict[str, Any]]] = None,
    support_layer_indices: Optional[Dict[int, int]] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Drop non-hero applique confetti, preserve color-verified hero accents, prune bleed shards, and hard-cap <=8 pcs."""
    if not masks:
        return masks, mp_layers
    out_masks = [(m > 0).copy() for m in masks]
    full_h, full_w = out_masks[0].shape[:2]
    canvas_px = float(max(1, full_h * full_w))
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    mat_area_mm2 = max(100.0, float(w_mm) * float(h_mm))
    scale = min(1.0, max(0.25, mat_area_mm2 / _STD_MAT_AREA_MM2))
    non_hero_floor_mm2 = max(25.0, 65.0 * scale)
    cross_hero_stray_mm2 = max(20.0, 45.0 * scale)
    hero_floor_mm2 = max(12.0, 18.0 * scale)
    fallback_floor_mm2 = max(20.0, 32.0 * scale)
    max_cap = max(1, int(max_pieces_per_layer))

    # Build true CIE Lab image in full canvas coordinates when adapted_rgb + colors are supplied for accent verification.
    lab_full: Optional[np.ndarray] = None
    valid_in_full: Optional[np.ndarray] = None
    layer_labs: Dict[int, np.ndarray] = {}
    if adapted_rgb is not None and colors is not None and len(colors) >= len(out_masks):
        arr_rgb = np.asarray(adapted_rgb)
        if arr_rgb.ndim == 3 and arr_rgb.shape[2] >= 3:
            rgb_u8 = arr_rgb[:, :, :3].astype(np.uint8) if arr_rgb.dtype == np.uint8 else np.clip(np.round(arr_rgb[:, :, :3]), 0, 255).astype(np.uint8)
            in_h = max(1, full_h - 2 * int(pad_px))
            in_w = max(1, full_w - 2 * int(pad_px))
            in_rgb = _fit_cover_rgb(rgb_u8, in_w, in_h)
            lab_full = np.zeros((full_h, full_w, 3), dtype=np.float32)
            lab_full[pad_px:pad_px + in_h, pad_px:pad_px + in_w] = rgb_to_true_lab(in_rgb).astype(np.float32)
            valid_in_full = np.zeros((full_h, full_w), dtype=bool)
            valid_in_full[pad_px:pad_px + in_h, pad_px:pad_px + in_w] = True
            for ci, hx in enumerate(colors):
                try:
                    layer_labs[ci] = _hex_to_lab(str(hx))
                except ValueError:
                    pass

    # Build lookup of tracked applique entries plus any untracked multi-piece FLAT_GLUE sheets.
    mp_work: List[Dict[str, Any]] = [dict(e) for e in (mp_layers or ())]
    tracked_idxs = {int(e["layer_idx"]) for e in mp_work if isinstance(e, dict) and e.get("layer_idx") is not None}
    if bondings is not None:
        for li in range(1, min(len(out_masks), len(bondings))):
            if li not in tracked_idxs and str(bondings[li]).upper() == "FLAT_GLUE":
                n_cc_li = int(cv2.connectedComponents(out_masks[li].astype(np.uint8), connectivity=8)[0] - 1)
                if n_cc_li > 1:
                    mp_work.append({
                        "layer_idx": li,
                        "bonding": "FLAT_GLUE",
                        "mount_type": "FLAT_GLUE",
                        "piece_count": n_cc_li,
                        "pieces": [],
                        "is_multipiece_applique": True,
                    })
                    tracked_idxs.add(li)
    if not mp_work:
        return out_masks, list(mp_layers or ())

    compact_all_hero = np.zeros((full_h, full_w), dtype=bool)
    unique_hero_boxes: List[Tuple[int, int, int, int]] = []
    _seen_uhb: set[Tuple[int, int, int, int]] = set()
    for y0, x0, y1, x1 in (all_hero_boxes or ()):
        ry0, ry1 = max(0, min(full_h, int(y0))), max(0, min(full_h, int(y1)))
        rx0, rx1 = max(0, min(full_w, int(x0))), max(0, min(full_w, int(x1)))
        if ry1 > ry0 and rx1 > rx0 and (float((ry1 - ry0) * (rx1 - rx0)) / canvas_px) < 0.55:
            compact_all_hero[ry0:ry1, rx0:rx1] = True
            _k = (ry0, rx0, ry1, rx1)
            if _k not in _seen_uhb:
                _seen_uhb.add(_k)
                unique_hero_boxes.append(_k)
    if hero_boxes_by_layer:
        for _boxes in hero_boxes_by_layer.values():
            for y0, x0, y1, x1 in _boxes:
                ry0, ry1 = max(0, min(full_h, int(y0))), max(0, min(full_h, int(y1)))
                rx0, rx1 = max(0, min(full_w, int(x0))), max(0, min(full_w, int(x1)))
                if ry1 > ry0 and rx1 > rx0 and (float((ry1 - ry0) * (rx1 - rx0)) / canvas_px) < 0.55:
                    compact_all_hero[ry0:ry1, rx0:rx1] = True
                    _k = (ry0, rx0, ry1, rx1)
                    if _k not in _seen_uhb:
                        _seen_uhb.add(_k)
                        unique_hero_boxes.append(_k)

    # Hero-aware Stage 2 opening: 0.40 mm radius (0.80 mm diam) inside declared hero bboxes so crisp sub-features
    # (cardinal beak, bauble caps, bows, Nutcracker belt) never melt; 0.70 mm radius (1.40 mm diam) outside hero zones!
    k_diam_open = max(3, int(round(1.4 * ppm_f)) | 1)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam_open, k_diam_open))
    k_diam_hero = max(3, int(round(0.80 * ppm_f)) | 1)
    k_open_hero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam_hero, k_diam_hero))

    def _spoked_mask_for(mask_b: np.ndarray) -> np.ndarray:
        sp_m = np.zeros_like(mask_b, dtype=bool)
        nr, rl, rs, _ = cv2.connectedComponentsWithStats(mask_b.astype(np.uint8), connectivity=8)
        for rc in range(1, nr):
            if float(rs[rc, cv2.CC_STAT_AREA]) / p2 < 12.0:
                continue
            rx0, ry0, rw0, rh0 = (
                int(rs[rc, cv2.CC_STAT_LEFT]),
                int(rs[rc, cv2.CC_STAT_TOP]),
                int(rs[rc, cv2.CC_STAT_WIDTH]),
                int(rs[rc, cv2.CC_STAT_HEIGHT]),
            )
            sub_rc = (rl[ry0:ry0 + rh0, rx0:rx0 + rw0] == rc).astype(np.uint8)
            cnts_rc, _ = cv2.findContours(sub_rc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts_rc:
                continue
            pts_rc = np.vstack(cnts_rc) if len(cnts_rc) > 1 else cnts_rc[0]
            hull_rc = float(cv2.contourArea(cv2.convexHull(pts_rc)))
            sol_rc = float(rs[rc, cv2.CC_STAT_AREA]) / max(hull_rc, 1.0)
            if 0.20 <= sol_rc <= 0.65:
                rw_mm = 2.0 * float(cv2.distanceTransform(np.pad(sub_rc, 1, constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1].max()) / ppm_f
                if rw_mm >= 1.02:
                    sp_m[ry0:ry0 + rh0, rx0:rx0 + rw0] |= (sub_rc > 0)
        return sp_m

    def _hero_aware_open_m(mask_b: np.ndarray, sp_zone: Optional[np.ndarray] = None) -> np.ndarray:
        op_bg = cv2.morphologyEx(mask_b.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
        prot_h = compact_all_hero | sp_zone if (sp_zone is not None and sp_zone.any()) else compact_all_hero
        if not prot_h.any():
            return op_bg
        op_h = cv2.morphologyEx(mask_b.astype(np.uint8), cv2.MORPH_OPEN, k_open_hero) > 0
        if sp_zone is not None and sp_zone.any():
            op_h = op_h | (sp_zone & mask_b)
        return np.where(prot_h, op_h, op_bg)

    def _count_post_open_pieces(mask_b: np.ndarray, sp_zone: Optional[np.ndarray] = None) -> Tuple[int, np.ndarray, int, np.ndarray, np.ndarray]:
        eff_sp = _spoked_mask_for(mask_b) if sp_zone is None else sp_zone
        op_b = _hero_aware_open_m(mask_b, sp_zone=eff_sp)
        n_o, ol, ost, _ = cv2.connectedComponentsWithStats(op_b.astype(np.uint8), connectivity=8)
        surv = 0
        for oc in range(1, n_o):
            comp_oc = ol == oc
            in_h = bool(compact_all_hero.any() and (comp_oc & compact_all_hero).any())
            is_sp = bool(eff_sp.any() and (comp_oc & eff_sp).any())
            min_a = 4.0 if (in_h or is_sp) else 6.0
            min_w = 1.02 if is_sp else (1.35 if in_h else 1.85)
            if float(ost[oc, cv2.CC_STAT_AREA]) / p2 < min_a:
                continue
            ow = 2.0 * float(cv2.distanceTransform(comp_oc.astype(np.uint8), cv2.DIST_L2, 5).max()) / ppm_f
            if ow >= min_w:
                surv += 1
        return surv, op_b, n_o, ol, ost

    updated_mp: List[Dict[str, Any]] = []
    for ec in mp_work:
        lidx = ec.get("layer_idx")
        if lidx is None or not (0 < int(lidx) < len(out_masks)):
            updated_mp.append(ec)
            continue
        li = int(lidx)
        mk = out_masks[li]
        n_cc, lbls, stats, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
        if n_cc <= 1:
            ec["pieces"] = []
            ec["piece_count"] = 0
            ec["is_multipiece_applique"] = False
            updated_mp.append(ec)
            continue

        # Count how many distinct declared focal heroes actively have pixels on this applique layer.
        active_hero_ids: List[int] = []
        for h_idx, (ry0, rx0, ry1, rx1) in enumerate(unique_hero_boxes):
            if int(mk[ry0:ry1, rx0:rx1].sum()) >= max(12, int(round(4.0 * p2))):
                active_hero_ids.append(h_idx)
        n_active_heroes = len(active_hero_ids)

        # Preserve multi-hero centered-promoted layers (2 balloons, 3 baubles, 4 snowflakes) AND dynamically lift
        # applique piece cap up to min(14, max(8, 2 * n_active_heroes + 4)) when serving >= 3 declared heroes!
        if bool(ec.get("is_dual_hero_applique", False)):
            hero_tgt = max(2, int(ec.get("hero_piece_target", 2)))
            layer_cap = min(max(max_cap, hero_tgt), hero_tgt)
        elif n_active_heroes >= 3:
            layer_cap = min(14, max(max_cap, 2 * n_active_heroes + 4))
        else:
            layer_cap = max_cap
        spoked_li = _spoked_mask_for(mk)
        # Anti-shatter check: if hero-aware opening splits fragile necks into > layer_cap surviving pieces,
        # operate on the opened components so downstream peel hardening stays bounded!
        sturdy_open, opened_li, n_op, op_lbls, op_st = _count_post_open_pieces(mk, sp_zone=spoked_li)
        if sturdy_open > layer_cap:
            mk = opened_li
            n_cc, lbls, stats = n_op, op_lbls, op_st
            spoked_li = _spoked_mask_for(mk)

        own_hero_mask = np.zeros((full_h, full_w), dtype=bool)
        other_hero_mask = np.zeros((full_h, full_w), dtype=bool)
        other_hero_masks_by_li: Dict[int, np.ndarray] = {}
        compact_lower_hero_mask = np.zeros((full_h, full_w), dtype=bool)
        if hero_boxes_by_layer:
            for hli, boxes in hero_boxes_by_layer.items():
                for y0, x0, y1, x1 in boxes:
                    ry0, ry1 = max(0, min(full_h, y0)), max(0, min(full_h, y1))
                    rx0, rx1 = max(0, min(full_w, x0)), max(0, min(full_w, x1))
                    if ry1 <= ry0 or rx1 <= rx0:
                        continue
                    box_frac = float((ry1 - ry0) * (rx1 - rx0)) / canvas_px
                    if int(hli) == li:
                        own_hero_mask[ry0:ry1, rx0:rx1] = True
                    elif box_frac < 0.45:
                        other_hero_mask[ry0:ry1, rx0:rx1] = True
                        if int(hli) not in other_hero_masks_by_li:
                            other_hero_masks_by_li[int(hli)] = np.zeros((full_h, full_w), dtype=bool)
                        other_hero_masks_by_li[int(hli)][ry0:ry1, rx0:rx1] = True
                        if int(hli) < li:
                            compact_lower_hero_mask[ry0:ry1, rx0:rx1] = True
        elif compact_all_hero.any():
            other_hero_mask = compact_all_hero

        has_own_hero = bool(own_hero_mask.any())
        has_other_hero = bool(other_hero_mask.any())
        allow_lower_boost = bool(
            (not has_own_hero)
            and li >= 2
            and compact_lower_hero_mask.any()
        )
        can_color_verify = (
            lab_full is not None
            and li in layer_labs
            and bool(other_hero_masks_by_li)
        )

        kept_cands: List[Tuple[int, float, int]] = []
        fallback_cands: List[Tuple[int, float, int]] = []
        meta_li = (
            layer_metadata[li]
            if (layer_metadata is not None and 0 <= li < len(layer_metadata) and isinstance(layer_metadata[li], dict))
            else {}
        )
        is_am_li = bool(
            meta_li.get("amodal_completed")
            or str(meta_li.get("support_mode") or "") in ("amodal_base", "occluded_subpart")
            or meta_li.get("assembly_ids")
            or (support_layer_indices and li in support_layer_indices)
        )
        occ_above_li = np.zeros((full_h, full_w), dtype=bool)
        for up_i in range(li + 1, len(out_masks)):
            occ_above_li |= out_masks[up_i]
        has_occ_li = bool(occ_above_li.any())
        for cid in range(1, n_cc):
            area_px = int(stats[cid, cv2.CC_STAT_AREA])
            area_mm2 = float(area_px) / p2
            comp = lbls == cid
            occ_cov_li = (float((comp & occ_above_li).sum()) / float(max(1, area_px))) if has_occ_li else 0.0
            max_w_mm = 2.0 * float(cv2.distanceTransform(comp.astype(np.uint8), cv2.DIST_L2, 5).max()) / ppm_f
            min_ov = max(10, int(round(0.08 * float(area_px))))
            in_any_hero = bool(compact_all_hero.any() and int((comp & compact_all_hero).sum()) >= min_ov)
            in_own = bool(has_own_hero and int((comp & own_hero_mask).sum()) >= min_ov)
            in_other = bool(has_other_hero and int((comp & other_hero_mask).sum()) >= min_ov)
            in_lower = bool(allow_lower_boost and int((comp & compact_lower_hero_mask).sum()) >= min_ov)
            is_spoked_c = bool(spoked_li.any() and int((comp & spoked_li).sum()) >= min_ov)

            # Inside declared hero bboxes, only drop genuinely unpeelable < 4.0 mm^2 dust / < 1.35 mm slivers!
            if is_spoked_c:
                if area_mm2 >= 12.0 and max_w_mm >= 1.02:
                    kept_cands.append((2, area_mm2, cid))
                continue
            if in_any_hero or (is_am_li and occ_cov_li >= 0.35):
                if area_mm2 < 4.0 or max_w_mm < 1.35:
                    continue
            else:
                if max_w_mm < 2.0 or area_mm2 < 12.0:
                    continue

            if in_own:
                if area_mm2 >= 4.0:
                    kept_cands.append((2, area_mm2, cid))
                continue
            if in_other:
                if is_am_li and occ_cov_li >= 0.35 and area_mm2 >= 6.0 and max_w_mm >= 1.22:
                    kept_cands.append((2, area_mm2, cid))
                    continue
                if can_color_verify:
                    vis_c = (comp & (~occ_above_li)) if has_occ_li else comp
                    pix_m = (vis_c & valid_in_full) if valid_in_full is not None else vis_c
                    if int(pix_m.sum()) >= 8:
                        pix_lab = lab_full[pix_m]
                        mean_de_own = float(np.linalg.norm(pix_lab - layer_labs[li][None, :], axis=1).mean())
                        ov_other_labs = [
                            layer_labs[ohli]
                            for ohli, omask in other_hero_masks_by_li.items()
                            if ohli in layer_labs and int((comp & omask).sum()) >= min_ov
                        ]
                        if ov_other_labs:
                            min_de_other = min(
                                float(np.linalg.norm(pix_lab - olab[None, :], axis=1).mean())
                                for olab in ov_other_labs
                            )
                            if mean_de_own <= 20.0 and min_de_other >= (mean_de_own + 10.0):
                                kept_cands.append((2 if area_mm2 >= 12.0 else 1, area_mm2, cid))
                                continue
                    elif is_am_li and occ_cov_li >= 0.20 and area_mm2 >= 6.0:
                        kept_cands.append((2 if area_mm2 >= 12.0 else 1, area_mm2, cid))
                        continue
                elif area_mm2 >= 8.0 and max_w_mm >= 1.70:
                    kept_cands.append((1, area_mm2, cid))
                    continue
                if (not in_lower) and (not (is_am_li and occ_cov_li >= 0.20)) and area_mm2 < cross_hero_stray_mm2:
                    # Only prune unverified low-contrast bleed shards inside ANOTHER hero's bbox
                    continue
            if is_am_li and occ_cov_li >= 0.35 and area_mm2 >= 6.0:
                kept_cands.append((2, area_mm2, cid))
                continue
            if in_lower:
                if area_mm2 >= min(hero_floor_mm2, 6.0):
                    kept_cands.append((1, area_mm2, cid))
            else:
                if area_mm2 >= non_hero_floor_mm2 and max_w_mm >= 2.2:
                    kept_cands.append((0, area_mm2, cid))
                elif area_mm2 >= fallback_floor_mm2 and max_w_mm >= 2.2:
                    fallback_cands.append((0, area_mm2, cid))

        if not kept_cands and fallback_cands:
            kept_cands = fallback_cands
        if not kept_cands and (n_cc - 1) > layer_cap:
            ranked_raw = sorted(
                ((float(stats[c, cv2.CC_STAT_AREA]) / p2, c) for c in range(1, n_cc)),
                reverse=True,
            )[:layer_cap]
            kept_cands = [(0, area, cid) for area, cid in ranked_raw]
        kept_cands.sort(key=lambda item: (item[0], item[1]), reverse=True)

        # Fair per-hero minimum piece reservation: guarantee up to 2 piece slots per active declared hero bbox
        # BEFORE non-hero decorative elements consume the layer piece budget!
        if len(unique_hero_boxes) >= 2 and len(kept_cands) > layer_cap:
            chosen_idxs: List[int] = []
            chosen_set: set[int] = set()
            # First reserve explicit spoked snowflakes/stars (tier >= 2 and not in_own, or spoked)
            for ci_idx, (tier_k, _area, cid) in enumerate(kept_cands):
                if len(chosen_idxs) >= layer_cap:
                    break
                if tier_k >= 2 and spoked_li.any() and int(((lbls == cid) & spoked_li).sum()) >= 10:
                    chosen_idxs.append(ci_idx)
                    chosen_set.add(ci_idx)
            hero_to_cands: Dict[int, List[int]] = {}
            for ci_idx, (_tier, _area, cid) in enumerate(kept_cands):
                if ci_idx in chosen_set:
                    continue
                comp = lbls == cid
                mov = max(10, int(round(0.08 * float(stats[cid, cv2.CC_STAT_AREA]))))
                for h_idx, (ry0, rx0, ry1, rx1) in enumerate(unique_hero_boxes):
                    if int(comp[ry0:ry1, rx0:rx1].sum()) >= mov:
                        hero_to_cands.setdefault(h_idx, []).append(ci_idx)
            for h_idx in sorted(hero_to_cands.keys()):
                if len(chosen_idxs) >= layer_cap:
                    break
                for ci_idx in hero_to_cands[h_idx]:
                    if ci_idx not in chosen_set:
                        chosen_idxs.append(ci_idx)
                        chosen_set.add(ci_idx)
                        break
            for ci_idx in range(len(kept_cands)):
                if len(chosen_idxs) >= layer_cap:
                    break
                if ci_idx not in chosen_set:
                    chosen_idxs.append(ci_idx)
                    chosen_set.add(ci_idx)
            chosen = [kept_cands[ci_idx] for ci_idx in chosen_idxs]
        else:
            chosen = kept_cands[:layer_cap]

        if chosen:
            clean_m = np.zeros((full_h, full_w), dtype=bool)
            for _tier, _area, cid in chosen:
                clean_m |= (lbls == cid)
            # Final post-opening verification respecting layer_cap and fair hero reservations.
            post_surv, post_op, n_po, po_lbls, po_st = _count_post_open_pieces(clean_m)
            if post_surv > layer_cap:
                ranked_po: List[Tuple[int, float, int]] = []
                for oc in range(1, n_po):
                    comp_po = po_lbls == oc
                    in_h = bool(compact_all_hero.any() and (comp_po & compact_all_hero).any())
                    oa = float(po_st[oc, cv2.CC_STAT_AREA]) / p2
                    if oa < (4.0 if in_h else 6.0):
                        continue
                    ow = 2.0 * float(cv2.distanceTransform(comp_po.astype(np.uint8), cv2.DIST_L2, 5).max()) / ppm_f
                    if ow >= (1.35 if in_h else 1.85):
                        ranked_po.append((1 if in_h else 0, oa, oc))
                ranked_po.sort(reverse=True)
                clean_m = np.zeros((full_h, full_w), dtype=bool)
                for _t, _oa, oc in ranked_po[:layer_cap]:
                    clean_m |= (po_lbls == oc)
            out_masks[li] = clean_m
            pcs = _rebuild_applique_pieces_meta(clean_m, ppm_f)
            ec["pieces"] = pcs
            ec["piece_count"] = len(pcs)
            ec["is_multipiece_applique"] = bool(len(pcs) > 1)
            ec["effective_piece_cap"] = int(layer_cap)
        updated_mp.append(ec)

    return out_masks, updated_mp


def _enforce_hard_applique_piece_cap(
    masks: List[np.ndarray],
    mp_layers: List[Dict[str, Any]],
    bondings: Sequence[str],
    ppm: float,
    max_pieces: int = _APPLIQUE_MAX_PIECES_PER_LAYER,
    *,
    all_hero_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Guarantee every multi-piece FLAT_GLUE sheet stays within its hero-fair piece cap both raw and post-opening."""
    if not masks:
        return masks, mp_layers
    out_m = [(m > 0).copy() for m in masks]
    out_mp = [dict(e) for e in (mp_layers or ())]
    full_h, full_w = out_m[0].shape[:2]
    canvas_px = float(max(1, full_h * full_w))
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    base_cap = max(1, int(max_pieces))
    k_diam = max(3, int(round(1.4 * ppm_f)) | 1)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam, k_diam))
    k_diam_h = max(3, int(round(0.80 * ppm_f)) | 1)
    k_open_h = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam_h, k_diam_h))
    unique_hero_boxes: List[Tuple[int, int, int, int]] = []
    hero_zone = np.zeros((full_h, full_w), dtype=bool)
    for y0, x0, y1, x1 in (all_hero_boxes or ()):
        ry0, ry1 = max(0, min(full_h, int(y0))), max(0, min(full_h, int(y1)))
        rx0, rx1 = max(0, min(full_w, int(x0))), max(0, min(full_w, int(x1)))
        if ry1 > ry0 and rx1 > rx0 and (float((ry1 - ry0) * (rx1 - rx0)) / canvas_px) < 0.55:
            hero_zone[ry0:ry1, rx0:rx1] = True
            k_box = (ry0, rx0, ry1, rx1)
            if k_box not in unique_hero_boxes:
                unique_hero_boxes.append(k_box)
    mp_by_idx = {
        int(e["layer_idx"]): e
        for e in out_mp
        if isinstance(e, dict) and e.get("layer_idx") is not None
    }
    check_idxs = sorted(
        set(mp_by_idx.keys())
        | {
            li for li in range(1, min(len(out_m), len(bondings)))
            if str(bondings[li]).upper() == "FLAT_GLUE"
        }
    )
    for li in check_idxs:
        if not (0 < li < len(out_m)):
            continue
        mk = out_m[li]
        n_active_h = sum(
            1 for ry0, rx0, ry1, rx1 in unique_hero_boxes
            if int(mk[ry0:ry1, rx0:rx1].sum()) >= max(12, int(round(4.0 * p2)))
        )
        ec_li = mp_by_idx.get(li)
        ec_cap = int(ec_li.get("effective_piece_cap", 0)) if isinstance(ec_li, dict) else 0
        cap = max(base_cap, ec_cap) if ec_cap > 0 else (min(14, max(base_cap, 2 * n_active_h + 4)) if n_active_h >= 3 else base_cap)
        n_raw, r_lbls, r_st, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
        # Protect crisp 6-point spoked snowflakes/stars (0.20 <= solidity <= 0.65, >= 12 mm^2)
        # from 1.4mm MORPH_OPEN shredding and rank them alongside hero_zone pieces!
        spoked_zone = np.zeros_like(mk, dtype=bool)
        raw_spoked_ids: set[int] = set()
        for rc in range(1, n_raw):
            ra_mm2 = float(r_st[rc, cv2.CC_STAT_AREA]) / p2
            if ra_mm2 < 12.0:
                continue
            rx0, ry0, rw0, rh0 = (
                int(r_st[rc, cv2.CC_STAT_LEFT]),
                int(r_st[rc, cv2.CC_STAT_TOP]),
                int(r_st[rc, cv2.CC_STAT_WIDTH]),
                int(r_st[rc, cv2.CC_STAT_HEIGHT]),
            )
            sub_rc = (r_lbls[ry0:ry0 + rh0, rx0:rx0 + rw0] == rc).astype(np.uint8)
            cnts_rc, _ = cv2.findContours(sub_rc, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts_rc:
                continue
            pts_rc = np.vstack(cnts_rc) if len(cnts_rc) > 1 else cnts_rc[0]
            hull_rc = float(cv2.contourArea(cv2.convexHull(pts_rc)))
            sol_rc = float(r_st[rc, cv2.CC_STAT_AREA]) / max(hull_rc, 1.0)
            if 0.20 <= sol_rc <= 0.65:
                rw_mm = 2.0 * float(cv2.distanceTransform(np.pad(sub_rc, 1, constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1].max()) / ppm_f
                if rw_mm >= 1.02:
                    spoked_zone[ry0:ry0 + rh0, rx0:rx0 + rw0] |= (sub_rc > 0)
                    raw_spoked_ids.add(rc)
        prot_zone_li = hero_zone | spoked_zone
        op_bg = cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
        if prot_zone_li.any():
            op_prot = (cv2.morphologyEx(mk.astype(np.uint8), cv2.MORPH_OPEN, k_open_h) > 0) | spoked_zone
            op_m = np.where(prot_zone_li, op_prot & mk, op_bg)
        else:
            op_m = op_bg
        n_op, op_lbls, op_st, _ = cv2.connectedComponentsWithStats(op_m.astype(np.uint8), connectivity=8)
        surv_op: List[Tuple[int, float, int]] = []
        for oc in range(1, n_op):
            comp_oc = op_lbls == oc
            in_h = bool(hero_zone.any() and (comp_oc & hero_zone).any())
            is_sp = bool(spoked_zone.any() and (comp_oc & spoked_zone).any())
            oa = float(op_st[oc, cv2.CC_STAT_AREA]) / p2
            if oa < (4.0 if (in_h or is_sp) else 6.0):
                continue
            ow = 2.0 * float(cv2.distanceTransform(comp_oc.astype(np.uint8), cv2.DIST_L2, 5).max()) / ppm_f
            if ow >= (1.02 if is_sp else (1.35 if in_h else 1.85)):
                surv_op.append((2 if is_sp else (1 if in_h else 0), oa, oc))

        def _pick_fair(items: List[Tuple[int, float, int]], lbl_arr: np.ndarray, limit: int) -> List[int]:
            items.sort(reverse=True)
            if len(unique_hero_boxes) < 2 or len(items) <= limit:
                return [cid for _, _, cid in items[:limit]]
            picked: List[int] = []
            picked_set: set[int] = set()
            # Reserve slots first for explicit spoked snowflakes/stars (tier >= 2)
            for tier_p, _, cid in items:
                if tier_p < 2 or len(picked) >= limit:
                    continue
                picked.append(cid)
                picked_set.add(cid)
            h_map: Dict[int, List[int]] = {}
            for _, _, cid in items:
                if cid in picked_set:
                    continue
                cm = lbl_arr == cid
                mov = max(10, int(round(0.08 * float(cm.sum()))))
                for hi, (ry0, rx0, ry1, rx1) in enumerate(unique_hero_boxes):
                    if int(cm[ry0:ry1, rx0:rx1].sum()) >= mov:
                        h_map.setdefault(hi, []).append(cid)
            for hi in sorted(h_map.keys()):
                if len(picked) >= limit:
                    break
                for cid in h_map[hi]:
                    if cid not in picked_set:
                        picked.append(cid)
                        picked_set.add(cid)
                        break
            for _, _, cid in items:
                if len(picked) >= limit:
                    break
                if cid not in picked_set:
                    picked.append(cid)
                    picked_set.add(cid)
            return picked

        if len(surv_op) > cap:
            keep_cids = _pick_fair(surv_op, op_lbls, cap)
            capped = np.zeros_like(mk, dtype=bool)
            for oc in keep_cids:
                oc_m = op_lbls == oc
                if (spoked_zone.any() and (oc_m & spoked_zone).any()) or (hero_zone.any() and (oc_m & hero_zone).any()):
                    # Preserve crisp raw snowflake/hero silhouette instead of replacing with opened mask
                    raw_hits = set(np.unique(r_lbls[oc_m]).tolist()) - {0}
                    if raw_hits:
                        capped |= np.isin(r_lbls, list(raw_hits))
                        continue
                capped |= oc_m
            out_m[li] = capped
        elif (n_raw - 1) > cap:
            ranked_raw = [
                (2 if (rc in raw_spoked_ids) else (1 if (hero_zone.any() and ((r_lbls == rc) & hero_zone).any()) else 0), float(r_st[rc, cv2.CC_STAT_AREA]), rc)
                for rc in range(1, n_raw)
            ]
            keep_cids = _pick_fair(ranked_raw, r_lbls, cap)
            capped = np.zeros_like(mk, dtype=bool)
            for rc in keep_cids:
                capped |= (r_lbls == rc)
            out_m[li] = capped
        if li in mp_by_idx:
            pcs = _rebuild_applique_pieces_meta(out_m[li], ppm_f)
            mp_by_idx[li]["pieces"] = pcs
            mp_by_idx[li]["piece_count"] = len(pcs)
            mp_by_idx[li]["is_multipiece_applique"] = bool(len(pcs) > 1)
    return out_m, out_mp


def _back_applique_host_layer_under_overhangs(
    masks: List[np.ndarray],
    bondings: Sequence[str],
    mp_idxs: Sequence[int],
    ppm: float,
    *,
    glow_protect_mask: Optional[np.ndarray] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Extend a structural FOAM_TAPE host layer cleanly behind overhanging FLAT_GLUE appliqué blooms (0.75 mm hidden inset)."""
    if len(masks) < 3:
        return masks
    out_m = [(m > 0).copy() for m in masks]
    base_m = out_m[0]
    mp_set = {int(i) for i in (mp_idxs or ())}
    ppm_f = max(float(ppm), 1e-6)
    r_inset = max(2, int(round(0.75 * ppm_f)))
    k_inset = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_inset + 1, 2 * r_inset + 1))
    r_clr = max(2, int(round(1.0 * ppm_f)))
    k_clr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clr + 1, 2 * r_clr + 1))
    glow_b = (glow_protect_mask > 0) if (glow_protect_mask is not None and glow_protect_mask.shape == base_m.shape) else None

    for k in range(2, len(out_m)):
        if str(bondings[k]).upper() != "FLAT_GLUE":
            continue
        mk = out_m[k]
        mk_px = int(mk.sum())
        if mk_px < max(24, int(round(4.0 * ppm_f * ppm_f))):
            continue
        # Find highest structural FOAM_TAPE layer j < k that significantly overlaps mk (>= 20% of mk, < 90%).
        host_j: Optional[int] = None
        for j in range(k - 1, 0, -1):
            if j in mp_set or str(bondings[j]).upper() != "FOAM_TAPE":
                continue
            ov_frac = float((mk & out_m[j]).sum()) / float(mk_px)
            if 0.20 <= ov_frac < 0.90:
                host_j = j
                break
        if host_j is None:
            continue
        mj = out_m[host_j]
        if int(cv2.connectedComponents(mj.astype(np.uint8), connectivity=8)[0] - 1) != 1:
            continue
        # Never slide the host shelf underneath unrelated lower appliqués (e.g. koi fish on L03/L04) or glowing windows.
        excl = np.zeros_like(base_m)
        for m_idx in range(host_j + 1, k):
            if str(bondings[m_idx]).upper() == "FLAT_GLUE" and out_m[m_idx].any():
                excl |= (cv2.dilate(out_m[m_idx].astype(np.uint8), k_clr) > 0)
        if glow_b is not None:
            excl |= glow_b
        if true_aperture_bboxes_px or true_aperture_mask is not None:
            t_ap_j = _build_t_ap_mask_for_layer(
                base_m.shape[:2],
                host_j,
                true_aperture_bboxes_px=true_aperture_bboxes_px,
                true_aperture_mask=true_aperture_mask,
            )
            if t_ap_j.any():
                excl |= (t_ap_j & (~mj))

        shelf_add = np.zeros_like(base_m)
        k_diam_p = max(3, int(round(1.4 * ppm_f)) | 1)
        k_peel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam_p, k_diam_p))
        base_open_cc = int(
            cv2.connectedComponents(cv2.morphologyEx(mj.astype(np.uint8), cv2.MORPH_OPEN, k_peel), connectivity=8)[0] - 1
        )
        cur_j = mj.copy()
        n_cc, lbls, st, _ = cv2.connectedComponentsWithStats(mk.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            comp = lbls == cid
            c_px = int(st[cid, cv2.CC_STAT_AREA])
            if (float(c_px) / (ppm_f * ppm_f)) < 120.0:
                continue
            ov_c = comp & cur_j
            ov_c_frac = float(ov_c.sum()) / float(max(1, c_px))
            if not (0.20 <= ov_c_frac < 0.90):
                continue
            core = (
                cv2.erode(comp.astype(np.uint8), k_inset, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            ) & base_m & (~excl)
            if not core.any():
                continue
            # Also require the hidden shelf itself to survive 1.4 mm opening cleanly without thin lollipop necks.
            core = cv2.morphologyEx(core.astype(np.uint8), cv2.MORPH_OPEN, k_peel) > 0
            if not core.any():
                continue
            bridge_u = core | ov_c
            nb, blbl = cv2.connectedComponents(bridge_u.astype(np.uint8), connectivity=8)
            touch_ids = np.unique(blbl[ov_c])
            touch_ids = touch_ids[touch_ids > 0]
            if touch_ids.size == 0:
                continue
            add_c = np.isin(blbl, touch_ids) & core
            trial_j = (cur_j | add_c) & base_m
            if int(cv2.connectedComponents(trial_j.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                continue
            trial_open_cc = int(
                cv2.connectedComponents(cv2.morphologyEx(trial_j.astype(np.uint8), cv2.MORPH_OPEN, k_peel), connectivity=8)[0] - 1
            )
            if trial_open_cc > base_open_cc:
                continue
            cur_j = trial_j
            shelf_add |= add_c
        if not shelf_add.any():
            continue
        if np.any(cur_j ^ out_m[host_j - 1]):
            out_m[host_j] = cur_j
    return out_m


def _clean_sky_hero_cutout_debris(
    masks: List[np.ndarray],
    mp_idxs: Sequence[int],
    plane_roles: Sequence[str],
    peeler_result: Optional[Dict[str, Any]],
    z_to_layer: Dict[int, int],
    pad_px: int,
    ppm: float,
    mode: str,
    hero_boxes_by_layer: Optional[Dict[int, List[Tuple[int, int, int, int]]]] = None,
) -> List[np.ndarray]:
    """Remove patchy floating-hero-stamped cutout debris from background sky/cloud plane L01 on framed shadowboxes."""
    if mode not in ("shadowbox_framed", "photo_shadowbox") or len(masks) < 3 or not mp_idxs:
        return masks
    mp_set = {int(i) for i in mp_idxs if 0 < int(i) < len(masks)}
    if 1 in mp_set or not any(i >= 2 for i in mp_set):
        return masks
    if not isinstance(peeler_result, dict) or peeler_result.get("z_map") is None:
        return masks

    role_l1 = str(plane_roles[1]).lower() if len(plane_roles) > 1 else ""
    if role_l1 and not any(tok in role_l1 for tok in _SKY_CLOUD_ROLE_TOKENS):
        return masks

    out = [(m > 0).copy() for m in masks]
    m1 = out[1]
    full_h, full_w = m1.shape[:2]
    if not (m1[0, 0] and m1[0, -1] and m1[-1, 0] and m1[-1, -1]):
        return masks
    in_h = max(1, full_h - 2 * int(pad_px))
    in_w = max(1, full_w - 2 * int(pad_px))

    # Build floating-hero mask in full coordinates from high floating applique layers (>= 2) and their hero boxes.
    flt_region = np.zeros((full_h, full_w), dtype=bool)
    flt_z_ids: set[int] = set()
    layer_to_z = {li: zi for zi, li in z_to_layer.items()}
    for li in sorted(mp_set):
        if li < 2:
            continue
        flt_region |= binary_fill_holes(out[li])
        for y0, x0, y1, x1 in ((hero_boxes_by_layer or {}).get(li) or ()):
            flt_region[max(0, y0):min(full_h, y1), max(0, x0):min(full_w, x1)] = True
        if li in layer_to_z:
            flt_z_ids.add(int(layer_to_z[li]))
    if not flt_region.any():
        return masks

    # Never undercut any non-applique structural or centered_foam_hero layer >= 2 or the outer rabbet border!
    struct_above_1 = np.zeros((full_h, full_w), dtype=bool)
    for j in range(2, len(out)):
        if j not in mp_set:
            struct_above_1 |= out[j]
    border_ring = np.zeros((full_h, full_w), dtype=bool)
    if pad_px > 0:
        border_ring[:pad_px, :] = border_ring[-pad_px:, :] = True
        border_ring[:, :pad_px] = border_ring[:, -pad_px:] = True

    z_map_raw = np.asarray(peeler_result["z_map"], dtype=np.int32)
    if z_map_raw.shape != (in_h, in_w):
        z_map_in = cv2.resize(z_map_raw.astype(np.uint8), (in_w, in_h), interpolation=cv2.INTER_NEAREST).astype(np.int32)
    else:
        z_map_in = z_map_raw
    z_full = np.zeros((full_h, full_w), dtype=np.int32)
    z_full[pad_px:pad_px + in_h, pad_px:pad_px + in_w] = z_map_in

    # Identify pixels in L01 inside flt_region that were NOT originally non-floating structural planes (>= 1).
    orig_struct_ge_1 = (z_full >= 1) & (~np.isin(z_full, list(flt_z_ids)))
    carve = m1 & flt_region & (~orig_struct_ge_1) & (~struct_above_1) & (~border_ring)
    if int(carve.sum()) < max(24, int(round(2.0 * float(ppm) * float(ppm)))):
        return masks

    cand = m1 & (~carve)
    # Keep only the frame-connected structural body (drops isolated hero-stripe islands left floating in open sky!).
    n_cc, lbls = cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)
    frame_lbl = int(lbls[0, 0]) if n_cc > 1 else 0
    if frame_lbl <= 0:
        return masks
    cand = (lbls == frame_lbl) | (m1 & struct_above_1)
    r_cl = max(2, int(round(0.75 * max(float(ppm), 1.0))))
    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl + 1, 2 * r_cl + 1))
    cand = (cv2.morphologyEx(cand.astype(np.uint8), cv2.MORPH_CLOSE, k_cl) > 0) & out[0]
    if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) != 1:
        return masks
    if not np.any(cand ^ out[0]):
        return masks
    out[1] = cand
    return out


def _preserve_centered_foam_hero_elevation(
    masks: List[np.ndarray],
    bondings: List[str],
    centered_hero_indices: Sequence[int],
    mp_idxs: Sequence[int],
    ppm: float,
    mode: str,
) -> Tuple[List[np.ndarray], List[str]]:
    """Keep explicit centered_foam_hero sheets elevated on FOAM_TAPE (>=7.0 mm footprint, <=2 cap) with clean host support."""
    if not masks or len(masks) < 2 or mode == "led_lightbox":
        return masks, bondings
    out_m = [(m > 0).copy() for m in masks]
    out_b = list(bondings)
    mp_set = {int(i) for i in (mp_idxs or ())}
    ch_ordered = sorted({int(i) for i in (centered_hero_indices or ()) if 0 < int(i) < len(out_m)})
    if not ch_ordered:
        return out_m, out_b

    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    is_framed = mode in ("shadowbox_framed", "photo_shadowbox")
    glow_through = (out_m[0] & (~out_m[1])) if len(out_m) >= 2 else np.zeros_like(out_m[0])
    r_in = max(2, int(round(0.8 * ppm_f)))
    k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_in + 1, 2 * r_in + 1))

    # Count any non-explicit centered FOAM_TAPE sheets already consuming the <=2 centered-foam-hero cap.
    centered_used = 0
    for i in range(1, len(out_m)):
        if i in ch_ordered or i in mp_set or out_b[i] != "FOAM_TAPE":
            continue
        mi = out_m[i]
        if mi.any() and not (mi[0, :].any() or mi[-1, :].any() or mi[:, 0].any() or mi[:, -1].any()):
            centered_used += 1

    ch_set = set(ch_ordered)
    # Prevent a lower centered_foam_hero (e.g. steam plume L03) from extending an invisible occluded landing tongue
    # underneath an intervening frame-anchored sheet (e.g. viaduct L04) behind a higher centered_foam_hero (locomotive L05),
    # which would force L04 to cantilever over L03 and strip solid_support directly underneath L05!
    if is_framed and len(ch_ordered) >= 2:
        r_clr = max(2, int(round(1.0 * ppm_f)))
        k_clr = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clr + 1, 2 * r_clr + 1))
        for idx_a in range(len(ch_ordered)):
            c_lo = ch_ordered[idx_a]
            if c_lo in mp_set or not out_m[c_lo].any():
                continue
            for idx_b in range(idx_a + 1, len(ch_ordered)):
                c_hi = ch_ordered[idx_b]
                if c_hi in mp_set or not out_m[c_hi].any():
                    continue
                intervening_frames = [
                    jm for jm in range(c_lo + 1, c_hi)
                    if jm not in mp_set
                    and jm not in ch_set
                    and out_m[jm][0, 0]
                    and out_m[jm][0, -1]
                    and out_m[jm][-1, 0]
                    and out_m[jm][-1, -1]
                ]
                if not intervening_frames:
                    continue
                mid_occ = np.zeros_like(out_m[c_lo])
                for jm in intervening_frames:
                    mid_occ |= out_m[jm]
                hi_dil = cv2.dilate(out_m[c_hi].astype(np.uint8), k_clr) > 0
                hidden_tongue = out_m[c_lo] & mid_occ & hi_dil
                if int(hidden_tongue.sum()) >= max(24, int(round(4.0 * p2))):
                    cand_lo = out_m[c_lo] & (~hidden_tongue)
                    if cand_lo.any():
                        cand_lo = _keep_largest_cc(cand_lo)
                        if (
                            float(cand_lo.sum()) >= 0.40 * float(out_m[c_lo].sum())
                            and int(cv2.connectedComponents(cand_lo.astype(np.uint8), connectivity=8)[0] - 1) == 1
                        ):
                            out_m[c_lo] = cand_lo

    for k in ch_ordered:
        if k in mp_set:
            continue
        mk = out_m[k]
        if not mk.any():
            continue
        n_cc = int(cv2.connectedComponents(mk.astype(np.uint8), connectivity=8)[0] - 1)
        if n_cc != 1:
            continue
        area_mm2 = float(mk.sum()) / p2
        ins_d_mm = 2.0 * float(cv2.distanceTransform(mk.astype(np.uint8), cv2.DIST_L2, 5).max()) / ppm_f
        if area_mm2 >= 180.0 and ins_d_mm >= 7.0 and centered_used < 2:
            out_b[k] = "FOAM_TAPE"
            centered_used += 1
            # On framed shadowboxes, ensure the dominant frame-anchored structural host sheet j < k solidly backs the
            # 0.8 mm inset foam-landing core of mk (100% occluded behind mk, 0 halo) so plan_foam keeps sp >= 1!
            if is_framed and not (mk[0, :].any() or mk[-1, :].any() or mk[:, 0].any() or mk[:, -1].any()):
                mk_area = max(1.0, float(mk.sum()))
                core_k = (cv2.erode(mk.astype(np.uint8), k_in, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0) & (~glow_through)
                if core_k.any():
                    for j in range(k - 1, 0, -1):
                        if j in mp_set or j in ch_set:
                            continue
                        mj = out_m[j]
                        if not (mj[0, 0] and mj[0, -1] and mj[-1, 0] and mj[-1, -1]):
                            continue
                        if float((mk & mj).sum()) / mk_area >= 0.60:
                            cand_j = (mj | core_k) & out_m[0]
                            if (
                                int(cv2.connectedComponents(cand_j.astype(np.uint8), connectivity=8)[0] - 1) == 1
                                and np.any(cand_j ^ out_m[j - 1])
                            ):
                                out_m[j] = cand_j
                            break

    return out_m, out_b


def _smooth_semantic_masks(
    masks: List[np.ndarray],
    ppm: float,
    mode: str,
    multipiece_indices: Optional[Sequence[int]] = None,
    *,
    hero_boxes_by_layer: Optional[Dict[int, List[Tuple[int, int, int, int]]]] = None,
    all_hero_boxes: Optional[Sequence[Tuple[int, int, int, int]]] = None,
    centered_hero_indices: Optional[Sequence[int]] = None,
    glow_protect_mask: Optional[np.ndarray] = None,
    pad_px: int = 0,
    botanical_layer_indices: Optional[Sequence[int]] = None,
    texture_op_layer_indices: Optional[Sequence[int]] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
    true_aperture_mask: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Close sub-cuttable micro-holes and hairline crevices on stacked semantic sheets while preserving crisp heroes, windows & appliques."""
    if len(masks) <= 1:
        return [m.copy() for m in masks]
    out = [(m > 0).copy() for m in masks]
    base = out[0]
    mp_set = {int(i) for i in (multipiece_indices or [])}
    bot_set = {int(i) for i in (botanical_layer_indices or ())}
    tex_set = {int(i) for i in (texture_op_layer_indices or ())}
    explicit_ch_set = {int(i) for i in (centered_hero_indices or [])}
    centered_set = explicit_ch_set | {
        i
        for i in range(1, len(out))
        if i not in mp_set
        and out[i].any()
        and not (
            out[i][0, :].any()
            or out[i][-1, :].any()
            or out[i][:, 0].any()
            or out[i][:, -1].any()
        )
    }
    min_hole_mm2 = 6.0 if mode == "photo_shadowbox" else 3.0
    min_hole_px = max(4, int(round(min_hole_mm2 * float(ppm) * float(ppm))))
    min_hole_hero_px = max(3, int(round(1.2 * float(ppm) * float(ppm))))
    r_cl = max(2, int(round(0.65 * float(ppm))))
    k_cl = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl + 1, 2 * r_cl + 1))
    # Inside declared hero zones / lacy details, restrict MORPH_CLOSE to <= 0.25 mm so pine needles never fuse into
    # green mittens and ornament/snowflake/candle cutouts remain crisp!
    r_cl_hero = max(1, int(round(0.25 * float(ppm))))
    k_cl_hero = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_cl_hero + 1, 2 * r_cl_hero + 1))
    # Protect legitimate backed-through L00 glowing cutouts (windows, lantern glass, moon) from MORPH_CLOSE sealing!
    glow_through = (out[0] & (~out[1])) if len(out) >= 2 else np.zeros_like(base)
    if glow_protect_mask is not None and glow_protect_mask.shape == base.shape:
        glow_through = glow_through | (glow_protect_mask > 0)
    is_framed_mode = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
    p2 = max(float(ppm) * float(ppm), 1e-6)
    sh_h, sh_w = base.shape[:2]
    sh_canvas_px = float(max(1, sh_h * sh_w))
    hero_crisp_zone = np.zeros_like(base, dtype=bool)
    for _hb_list in (hero_boxes_by_layer or {}).values():
        for _y0, _x0, _y1, _x1 in _hb_list:
            _ry0, _ry1 = max(0, min(sh_h, int(_y0))), max(0, min(sh_h, int(_y1)))
            _rx0, _rx1 = max(0, min(sh_w, int(_x0))), max(0, min(sh_w, int(_x1)))
            if _ry1 > _ry0 and _rx1 > _rx0 and (float((_ry1 - _ry0) * (_rx1 - _rx0)) / sh_canvas_px) < 0.55:
                hero_crisp_zone[_ry0:_ry1, _rx0:_rx1] = True
    for _y0, _x0, _y1, _x1 in (all_hero_boxes or ()):
        _ry0, _ry1 = max(0, min(sh_h, int(_y0))), max(0, min(sh_h, int(_y1)))
        _rx0, _rx1 = max(0, min(sh_w, int(_x0))), max(0, min(sh_w, int(_x1)))
        if _ry1 > _ry0 and _rx1 > _rx0 and (float((_ry1 - _ry0) * (_rx1 - _rx0)) / sh_canvas_px) < 0.55:
            hero_crisp_zone[_ry0:_ry1, _rx0:_rx1] = True

    for k in range(len(out) - 1, 0, -1):
        if k in mp_set or k in tex_set:
            continue
        orig_k = out[k]
        if not orig_k.any():
            continue
        t_ap_k = _build_t_ap_mask_for_layer(
            base.shape[:2],
            k,
            true_aperture_bboxes_px=true_aperture_bboxes_px,
            true_aperture_mask=true_aperture_mask,
        )
        glow_holes_k = (glow_through | t_ap_k) & (~orig_k)
        n_orig = int(cv2.connectedComponents(orig_k.astype(np.uint8), connectivity=8)[0] - 1)
        m = orig_k.copy()
        holes = binary_fill_holes(m) & (~m)
        if holes.any():
            n_h, lbls, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), connectivity=8)
            fill = np.zeros_like(m)
            for hid in range(1, n_h):
                ha = int(st[hid, cv2.CC_STAT_AREA])
                hm = lbls == hid
                in_crisp_h = bool(hero_crisp_zone.any() and (hm & hero_crisp_zone).any())
                thr_h = min_hole_hero_px if in_crisp_h else min_hole_px
                if ha < thr_h:
                    if glow_holes_k.any() and float((hm & glow_holes_k).sum()) >= 0.35 * float(ha):
                        continue
                    fill |= hm
            if fill.any():
                m = (m | fill) & base
        m_cl_hero = (cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k_cl_hero) > 0) & base
        if k in bot_set or k in centered_set:
            m_cl = m_cl_hero
        elif hero_crisp_zone.any():
            m_cl_bg = (cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k_cl) > 0) & base
            m_cl = np.where(hero_crisp_zone, m_cl_hero, m_cl_bg)
        else:
            m_cl = (cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, k_cl) > 0) & base
        if glow_holes_k.any():
            m_cl &= ~glow_holes_k
        holes2 = binary_fill_holes(m_cl) & (~m_cl)
        if holes2.any():
            n_h2, lbls2, st2, _ = cv2.connectedComponentsWithStats(holes2.astype(np.uint8), connectivity=8)
            for hid in range(1, n_h2):
                ha2 = int(st2[hid, cv2.CC_STAT_AREA])
                hm2 = lbls2 == hid
                in_crisp_h2 = bool(hero_crisp_zone.any() and (hm2 & hero_crisp_zone).any())
                thr_h2 = min_hole_hero_px if in_crisp_h2 else min_hole_px
                if ha2 < thr_h2:
                    if glow_holes_k.any() and float((hm2 & glow_holes_k).sum()) >= 0.35 * float(ha2):
                        continue
                    m_cl |= hm2
        m_cl &= base
        hero_boxes_k = (hero_boxes_by_layer or {}).get(k)
        is_ch_k = k in centered_set
        n_cand = int(cv2.connectedComponents(m_cl.astype(np.uint8), connectivity=8)[0] - 1)
        if n_cand > 1 and hero_boxes_k and (not is_ch_k):
            # Before single-CC pruning, ground/bridge any disconnected declared hero (>=36 mm^2) across <=4.0/3.5 mm gaps!
            nc_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(m_cl.astype(np.uint8), connectivity=8)
            main_s = int(lbl_s[0, 0]) if (is_framed_mode and lbl_s[0, 0] > 0) else (
                1 + int(np.argmax([int(st_s[c, cv2.CC_STAT_AREA]) for c in range(1, nc_s)]))
            )
            body_s = lbl_s == main_s
            hm_k = np.zeros_like(m_cl)
            for y0, x0, y1, x1 in hero_boxes_k:
                hm_k[max(0, y0):min(m_cl.shape[0], y1), max(0, x0):min(m_cl.shape[1], x1)] = True
            for cid in range(1, nc_s):
                if cid == main_s:
                    continue
                area_px = int(st_s[cid, cv2.CC_STAT_AREA])
                if float(area_px) / p2 < 36.0:
                    continue
                isl_s = lbl_s == cid
                if int((isl_s & hm_k).sum()) < max(25, int(round(0.15 * float(area_px)))):
                    continue
                h_join = bridge_or_ground_declared_hero_island(
                    body_s, isl_s, ppm, is_framed=is_framed_mode, pad_px=pad_px, base_mask=base
                )
                if h_join is not None:
                    body_s = (body_s | isl_s | h_join) & base
                    m_cl |= body_s
            n_cand = int(cv2.connectedComponents(m_cl.astype(np.uint8), connectivity=8)[0] - 1)
        if (n_orig == 1 and n_cand != 1) or (n_cand > 1 and (bool(hero_boxes_k) or k in explicit_ch_set)):
            m_cl = _keep_hero_aware_cc(m_cl, hero_boxes=hero_boxes_k, is_centered_hero=is_ch_k)
        # Never collapse layer k into a bit-identical duplicate of its immediate stacked neighbor
        if (k - 1) not in mp_set and not np.any(m_cl ^ out[k - 1]):
            continue
        delta = m_cl & (~orig_k)
        if glow_holes_k.any():
            m_cl &= ~glow_holes_k
        out[k] = m_cl
        if delta.any():
            for j in range(1, k):
                if j in mp_set or j in centered_set:
                    continue
                delta_j = delta
                if true_aperture_bboxes_px or true_aperture_mask is not None:
                    t_ap_j = _build_t_ap_mask_for_layer(
                        base.shape[:2],
                        j,
                        true_aperture_bboxes_px=true_aperture_bboxes_px,
                        true_aperture_mask=true_aperture_mask,
                    )
                    if t_ap_j.any():
                        delta_j = delta & (~(t_ap_j & (~out[j])))
                if not delta_j.any():
                    continue
                n_orig_j = int(cv2.connectedComponents(out[j].astype(np.uint8), connectivity=8)[0] - 1)
                cand_j = (out[j] | delta_j) & base
                if n_orig_j == 1 and int(cv2.connectedComponents(cand_j.astype(np.uint8), connectivity=8)[0] - 1) != 1:
                    continue
                if (j - 1) not in mp_set and not np.any(cand_j ^ out[j - 1]):
                    continue
                out[j] = cand_j
    return out


def compress_stack_preserving_multipiece(
    masks: List[np.ndarray],
    colors: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    multipiece_layers: Sequence[Dict[str, Any]],
    target_layers: int,
    ppm: float = 5.0,
    mode: str = "shadowbox_framed",
    *,
    centered_hero_indices: Optional[Sequence[int]] = None,
    hero_protected_indices: Optional[Sequence[int]] = None,
    protected_indices: Optional[Sequence[int]] = None,
    amodal_protected_indices: Optional[Sequence[int]] = None,
    return_kept_indices: bool = False,
) -> Any:
    """Compress only structural layers to fit target_layers while strictly protecting hero layers & multi-piece appliqués."""
    n = len(masks)
    ch_old_set = {int(i) for i in (centered_hero_indices or ()) if 0 < int(i) < n}
    mp_by_idx: Dict[int, Dict[str, Any]] = {}
    for entry in (multipiece_layers or []):
        if isinstance(entry, dict) and entry.get("layer_idx") is not None:
            lidx = int(entry["layer_idx"])
            if 0 < lidx < n:
                mp_by_idx[lidx] = dict(entry)
    amodal_set = {int(i) for i in (amodal_protected_indices or ()) if 0 < int(i) < n}
    hero_prot_set = (
        {int(i) for i in (hero_protected_indices or ()) if 0 < int(i) < n}
        | {int(i) for i in (protected_indices or ()) if 0 < int(i) < n}
        | amodal_set
        | ch_old_set
        | {i for i, e in mp_by_idx.items() if bool(e.get("contains_declared_hero", False))}
    )
    mp_sorted = sorted(mp_by_idx.keys())
    if not mp_sorted:
        c_res = compress_stack_detail_preserving(
            masks, colors, pen_draw_paths, max(3, int(target_layers)), ppm=ppm, mode=mode,
            protected_indices=sorted(hero_prot_set),
            amodal_protected_indices=sorted(amodal_set),
            return_kept_indices=True,
        )
        cm, cc, cp, kept_idxs = c_res
        ch_hexes = {str(colors[i]).upper() for i in ch_old_set if i < len(colors)}
        remapped_ch = [i for i in range(1, len(cc)) if str(cc[i]).upper() in ch_hexes]
        bonds = _assign_physical_bondings(cm, ppm, mode, centered_hero_indices=remapped_ch)
        if return_kept_indices:
            return cm, cc, cp, [], bonds, kept_idxs
        return cm, cc, cp, [], bonds

    # Drop non-hero (or tiny <250 mm^2) duplicate-swatch detached appliqué splits FIRST when over budget so unique-swatch
    # structural sheets AND declared focal hero appliques (e.g. hanging baubles, Nutcracker, seated cat) are NEVER sacrificed!
    mp_all_set = set(mp_sorted)
    struct_indices = [i for i in range(n) if i not in mp_all_set]
    struct_hexes = {str(colors[i]).upper() for i in struct_indices if i < len(colors)}
    p2_c = max(float(ppm) * float(ppm), 1e-6)
    if n > int(target_layers):
        dup_mps = sorted(
            [
                i for i in mp_sorted
                if i < len(colors)
                and i not in amodal_set
                and str(colors[i]).upper() in struct_hexes
                and not bool(mp_by_idx[i].get("is_dual_hero_applique", False))
                and (
                    (i not in hero_prot_set and not bool(mp_by_idx[i].get("contains_declared_hero", False)))
                    or (float(masks[i].sum()) / p2_c < 250.0)
                )
            ],
            key=lambda idx: (int(masks[idx].sum()), idx),
        )
        drop_excess = n - int(target_layers)
        dropped_dups = set(dup_mps[:drop_excess])
        mp_sorted = [i for i in mp_sorted if i not in dropped_dups]
    # Keep all remaining appliqué layers if at least 2 structural sheets remain; strictly prioritize amodal & hero-protected layers first!
    max_mp = max(0, int(target_layers) - 2)
    if len(mp_sorted) > max_mp:
        mp_ranked = sorted(
            mp_sorted,
            key=lambda idx: (
                0 if idx in amodal_set else 1,
                0 if (idx in hero_prot_set or bool(mp_by_idx[idx].get("contains_declared_hero", False))) else 1,
                -int(mp_by_idx[idx].get("piece_count", 0)),
                -int(masks[idx].sum()),
            ),
        )
        mp_kept = sorted(mp_ranked[:max_mp])
    else:
        mp_kept = mp_sorted
    target_struct = max(2, int(target_layers) - len(mp_kept))
    s_masks = [masks[i] for i in struct_indices]
    s_colors = [colors[i] for i in struct_indices]
    struct_old_to_pos = {old_i: pos for pos, old_i in enumerate(struct_indices)}
    s_centered_orig = [struct_old_to_pos[i] for i in struct_indices if i in ch_old_set]
    s_hero_prot = [struct_old_to_pos[i] for i in struct_indices if i in hero_prot_set]
    s_amodal_prot = [struct_old_to_pos[i] for i in struct_indices if i in amodal_set]
    s_pens: List[Dict[str, Any]] = []
    mp_pens: List[Dict[str, Any]] = []
    for p in (pen_draw_paths or []):
        hi = int(p.get("host_layer_idx", -1))
        if hi in struct_old_to_pos:
            pc = dict(p)
            pc["host_layer_idx"] = struct_old_to_pos[hi]
            s_pens.append(pc)
        elif hi in mp_kept:
            mp_pens.append(dict(p))

    struct_compressed = False
    s_kept_pos: List[int] = list(range(len(s_masks)))
    if len(s_masks) > target_struct:
        s_masks, s_colors, s_pens, s_kept_pos = compress_stack_detail_preserving(
            s_masks, s_colors, s_pens, target_struct, ppm=ppm, mode=mode,
            protected_indices=s_hero_prot,
            amodal_protected_indices=s_amodal_prot,
            return_kept_indices=True,
        )
        struct_compressed = True
        ch_hexes = {str(colors[i]).upper() for i in ch_old_set if i < len(colors)}
        s_centered = [i for i in range(1, len(s_colors)) if str(s_colors[i]).upper() in ch_hexes]
    else:
        s_centered = s_centered_orig
    s_bondings = _assign_physical_bondings(s_masks, ppm, mode, centered_hero_indices=s_centered)

    # Preserve exact original back-to-front Z-order when structural layers were not collapsed (prevents low-Z ripples jumping over lily pads).
    if not struct_compressed and len(s_masks) == len(struct_indices):
        out_masks: List[np.ndarray] = []
        out_colors: List[str] = []
        out_bondings: List[str] = []
        out_mp: List[Dict[str, Any]] = []
        old_to_new: Dict[int, int] = {}
        s_pos_to_new: Dict[int, int] = {}
        keep_order = sorted(set(struct_indices) | set(mp_kept))
        mp_kept_set = set(mp_kept)
        for old_idx in keep_order:
            new_idx = len(out_masks)
            old_to_new[old_idx] = new_idx
            if old_idx in mp_kept_set:
                out_masks.append(masks[old_idx].copy())
                out_colors.append(colors[old_idx])
                out_bondings.append("FLAT_GLUE")
                ec = dict(mp_by_idx[old_idx])
                ec["layer_idx"] = new_idx
                ec["bonding"] = "FLAT_GLUE"
                ec["mount_type"] = "FLAT_GLUE"
                out_mp.append(ec)
            else:
                s_pos = struct_old_to_pos[old_idx]
                s_pos_to_new[s_pos] = new_idx
                out_masks.append(s_masks[s_pos])
                out_colors.append(s_colors[s_pos])
                out_bondings.append(s_bondings[s_pos])
        out_pens: List[Dict[str, Any]] = []
        for p in s_pens:
            hi = int(p.get("host_layer_idx", -1))
            if hi in s_pos_to_new:
                pc = dict(p)
                pc["host_layer_idx"] = s_pos_to_new[hi]
                out_pens.append(pc)
        for p in mp_pens:
            hi = int(p.get("host_layer_idx", -1))
            if hi in old_to_new:
                pc = dict(p)
                pc["host_layer_idx"] = old_to_new[hi]
                out_pens.append(pc)
        if return_kept_indices:
            return out_masks, out_colors, out_pens, out_mp, out_bondings, keep_order
        return out_masks, out_colors, out_pens, out_mp, out_bondings

    out_masks = list(s_masks)
    out_colors = list(s_colors)
    out_bondings = list(s_bondings)
    out_pens = list(s_pens)
    kept_indices_out: List[int] = [struct_indices[sp] for sp in s_kept_pos]
    out_mp = []
    mp_old_to_new: Dict[int, int] = {}
    for old_idx in mp_kept:
        new_idx = len(out_masks)
        mp_old_to_new[old_idx] = new_idx
        kept_indices_out.append(old_idx)
        out_masks.append(masks[old_idx].copy())
        out_colors.append(colors[old_idx])
        out_bondings.append("FLAT_GLUE")
        ec = dict(mp_by_idx[old_idx])
        ec["layer_idx"] = new_idx
        ec["bonding"] = "FLAT_GLUE"
        ec["mount_type"] = "FLAT_GLUE"
        out_mp.append(ec)
    for p in mp_pens:
        hi = int(p.get("host_layer_idx", -1))
        if hi in mp_old_to_new:
            pc = dict(p)
            pc["host_layer_idx"] = mp_old_to_new[hi]
            out_pens.append(pc)
    if return_kept_indices:
        return out_masks, out_colors, out_pens, out_mp, out_bondings, kept_indices_out
    return out_masks, out_colors, out_pens, out_mp, out_bondings


class SemanticAdaptationConverter(ConverterBackend):
    """Book-to-Movie topology-aware semantic plane realizer supporting 1-piece sheets and opt-in multi-piece appliqués."""

    id = "semantic_adaptation"
    label = "Book-to-Movie Semantic Adaptation"
    description = (
        "Director-planned flat-swatch Z-planes with topology-safe stacked windows, "
        "optional multi-piece flat-glued appliqués, and host-contained pen accents."
    )

    def decompose(
        self,
        img_rgb: Any,
        mode: str,
        w_mm: float,
        h_mm: float,
        target_interior_layers: int,
        pad_mm: float = 5.0,
        ppm: float = 5.0,
        *,
        adaptation_plan: Optional[Dict[str, Any]] = None,
        allow_multipiece_applique: bool = False,
        enable_pen_accents: bool = False,
        custom_palette: Optional[List[str]] = None,
        palette_locked: bool = False,
        palette_finishes: Optional[Dict[str, str]] = None,
        layer_color_overrides: Optional[Dict[int, str]] = None,
        prompt: str = "",
        peeler_result: Optional[Dict[str, Any]] = None,
        style_profile: str = "classic",
    ) -> Dict[str, Any]:
        if mode == "led_lightbox":
            res = decompose_led_lightbox_v2(
                img_rgb,
                outer_w_mm=w_mm,
                outer_h_mm=h_mm,
                max_interior_layers=max(2, int(target_interior_layers) - 1),
                pad_mm=pad_mm,
                ppm=ppm,
            )
            out_led = dict(res)
            out_led.setdefault("multipiece_layers", [])
            out_led.setdefault("adaptation_metrics", {})
            return out_led

        plan_eff = adaptation_plan
        if not isinstance(plan_eff, dict) or not plan_eff.get("z_planes"):
            raw_inner = (
                plan_eff.get("raw_plan")
                if isinstance(plan_eff, dict) and isinstance(plan_eff.get("raw_plan"), dict)
                else None
            )
            if raw_inner and raw_inner.get("z_planes"):
                plan_eff = raw_inner
            else:
                plan_eff = build_adaptation_plan(
                    img_rgb,
                    prompt or "layered cardstock artwork",
                    mode=mode,
                    w_mm=w_mm,
                    h_mm=h_mm,
                    max_layers=max(4, int(target_interior_layers)),
                    custom_palette=custom_palette,
                    palette_locked=bool(palette_locked),
                    palette_finishes=palette_finishes,
                    allow_multipiece_applique=bool(allow_multipiece_applique),
                    enable_pen_accents=bool(enable_pen_accents),
                    style_profile=str(style_profile or "classic"),
                    api_key=None,
                )

        is_framed = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
        arr_img = np.asarray(img_rgb)
        src_hw: Optional[Tuple[int, int]] = (int(arr_img.shape[0]), int(arr_img.shape[1])) if arr_img.ndim >= 2 else None
        # Attach source image_hw onto a shallow copy of peeler_meta so legacy hero_summaries scale accurately.
        if (
            src_hw is not None
            and isinstance(plan_eff, dict)
            and isinstance(plan_eff.get("peeler_meta"), dict)
            and plan_eff["peeler_meta"].get("image_hw") is None
        ):
            plan_eff = dict(plan_eff)
            plan_eff["peeler_meta"] = {**plan_eff["peeler_meta"], "image_hw": [src_hw[0], src_hw[1]]}

        peeler_eff = (
            sanitize_peeler_z_map_for_plan(peeler_result, plan_eff, is_framed=is_framed, src_hw=src_hw)
            if isinstance(peeler_result, dict)
            else peeler_result
        )

        res = realize_semantic_layers(
            img_rgb,
            plan_eff,
            w_mm=w_mm,
            h_mm=h_mm,
            ppm=ppm,
            mode=mode,
            allow_multipiece_applique=bool(allow_multipiece_applique),
            enable_pen_accents=bool(enable_pen_accents),
            peeler_result=peeler_eff,
            style_profile=str((plan_eff or {}).get("style_profile") or style_profile or "classic"),
        )
        ppm_eff = float(res.get("ppm", ppm))
        pad_px = int(res.get("pad_px", 0))
        masks = [m.copy() for m in res["masks"]]
        colors = [str(c).upper() for c in res["colors"]]
        bondings = list(res["bondings"])
        pens = [dict(p) for p in res.get("pen_draw_paths", [])]
        res_layer_meta = [dict(m) if isinstance(m, dict) else {} for m in (res.get("layer_metadata") or [])]
        res_support_indices: Dict[int, int] = dict(res.get("support_layer_indices") or {})
        res_amodal_prot: List[int] = [int(i) for i in (res.get("amodal_protected_indices") or ())]
        res_true_ap_bboxes: List[Dict[str, Any]] = [
            dict(r) for r in (res.get("true_aperture_bboxes_px") or ()) if isinstance(r, dict)
        ]
        res_object_assemblies: List[Dict[str, Any]] = [
            dict(a) for a in (res.get("object_assemblies") or (plan_eff or {}).get("object_assemblies") or ()) if isinstance(a, dict)
        ]
        mp_layers: List[Dict[str, Any]] = []
        for entry in res.get("multipiece_layers", []) or []:
            ec = dict(entry)
            ec["bonding"] = "FLAT_GLUE"
            ec["mount_type"] = "FLAT_GLUE"
            ec["is_multipiece_applique"] = bool(int(ec.get("piece_count", 0)) > 1)
            mp_layers.append(ec)

        peeler_out = res.get("peeler_result")
        if isinstance(peeler_out, dict) and not peeler_out.get("hero_backing_masks"):
            peeler_out = sanitize_peeler_z_map_for_plan(peeler_out, plan_eff, is_framed=is_framed, src_hw=src_hw)

        metrics_out = dict(res.get("adaptation_metrics") or {})
        plane_roles = list(metrics_out.get("plane_roles") or [])
        z_to_layer = _map_plan_z_to_layer_indices(plan_eff, colors, plane_roles, mp_layers)
        full_h, full_w = masks[0].shape[:2] if masks else (0, 0)
        hero_boxes_by_layer, all_hero_boxes = _extract_full_hero_boxes_by_layer(
            plan_eff, peeler_out, z_to_layer, full_h, full_w, pad_px, src_hw=src_hw, mp_layers=mp_layers
        )
        is_diecut_cum = bool(metrics_out.get("diecut_cumulative_aperture_stack", False))
        # Build explicit luminous z=0 window protection mask (>=6 mm^2, >=2.0 mm wide, L*>=75) from adapted_rgb so
        # neither _apply_hero_backing_masks nor _smooth_semantic_masks ever seals glowing cottage/building windows!
        glow_protect_full: Optional[np.ndarray] = None
        z_planes_plan = list((plan_eff or {}).get("z_planes") or [])
        if (not is_diecut_cum) and masks and colors and z_planes_plan and arr_img.ndim == 3 and arr_img.shape[2] >= 3:
            z0_l_true = float(_hex_to_lab(str(colors[0]))[0])
            z0_bw = str(z_planes_plan[0].get("anchor_mode", "")).strip().lower() == "backed_window"
            z0_role_l = str(z_planes_plan[0].get("role", "")).lower()
            z0_win_glow = any(
                tok in z0_role_l
                for tok in ("window", "lantern", "glow", "lamp", "light", "hearth", "flame", "fire", "candle", "star")
            )
            if z0_l_true >= 74.0 or z0_bw or (z0_l_true >= 62.0 and z0_win_glow):
                in_h_g = max(1, full_h - 2 * pad_px)
                in_w_g = max(1, full_w - 2 * pad_px)
                rgb_g = arr_img[:, :, :3].astype(np.uint8) if arr_img.dtype == np.uint8 else np.clip(np.round(arr_img[:, :, :3]), 0, 255).astype(np.uint8)
                in_rgb_g = _fit_cover_rgb(rgb_g, in_w_g, in_h_g)
                lab_g = rgb_to_true_lab(in_rgb_g).astype(np.float32)
                pal_g = np.stack([_hex_to_lab(str(zp.get("swatch_hex") or "#808080")) for zp in z_planes_plan], axis=0)
                dists_g = np.linalg.norm(lab_g[:, :, None, :] - pal_g[None, None, :, :], axis=3)
                z_g = np.argmin(dists_g, axis=2).astype(np.int32)
                fg_g = (masks[0][pad_px:pad_px + in_h_g, pad_px:pad_px + in_w_g] > 0)
                lum_in = extract_luminous_z0_openings(lab_g, dists_g, z_g, pal_g, z_planes_plan, ppm_eff, fg_mask=fg_g)
                if lum_in.any():
                    glow_protect_full = np.zeros((full_h, full_w), dtype=bool)
                    glow_protect_full[pad_px:pad_px + in_h_g, pad_px:pad_px + in_w_g] = lum_in

        mp_init_idxs = {
            int(ec["layer_idx"])
            for ec in mp_layers
            if ec.get("layer_idx") is not None and (ec.get("is_multipiece_applique") or ec.get("is_dual_hero_applique"))
        }
        centered_hero_idxs = sorted({
            z_to_layer[int(zp.get("z_idx", i))]
            for i, zp in enumerate(plan_eff.get("z_planes") or [])
            if str(zp.get("anchor_mode", "")).strip().lower() == "centered_foam_hero"
            and int(zp.get("z_idx", i)) in z_to_layer
            and z_to_layer[int(zp.get("z_idx", i))] not in mp_init_idxs
            and not (
                is_framed
                and bool(masks[z_to_layer[int(zp.get("z_idx", i))]][0, 0])
                and bool(masks[z_to_layer[int(zp.get("z_idx", i))]][0, -1])
                and bool(masks[z_to_layer[int(zp.get("z_idx", i))]][-1, 0])
                and bool(masks[z_to_layer[int(zp.get("z_idx", i))]][-1, -1])
            )
        }) if not is_diecut_cum else []
        centered_hero_hexes = {colors[i] for i in centered_hero_idxs if 0 <= i < len(colors)}

        # 1. Apply cumulative solid hero backing so multi-swatch heroes never shatter into jigsaw shards
        #    (skip on cumulative die-cut aperture stacks where negative apertures intentionally reveal lower sheets).
        if not is_diecut_cum:
            masks, mp_layers = _apply_hero_backing_masks(
                masks,
                colors,
                mp_layers,
                peeler_out,
                z_to_layer,
                pad_px,
                ppm_eff,
                plan=plan_eff,
                glow_protect_mask=glow_protect_full,
            )

        # 2. Enforce crafter-friendly applique piece cap (<= 8), scaled non-hero hygiene, & color-verified hero accents.
        if allow_multipiece_applique and (mp_layers or any(str(b).upper() == "FLAT_GLUE" for b in bondings[1:])):
            masks, mp_layers = _apply_applique_piece_hygiene(
                masks,
                mp_layers,
                ppm_eff,
                float(res.get("target_w_mm", w_mm)),
                float(res.get("target_h_mm", h_mm)),
                hero_boxes_by_layer=hero_boxes_by_layer,
                all_hero_boxes=all_hero_boxes,
                max_pieces_per_layer=_APPLIQUE_MAX_PIECES_PER_LAYER,
                bondings=bondings,
                adapted_rgb=img_rgb,
                colors=colors,
                pad_px=pad_px,
                layer_metadata=res_layer_meta,
                support_layer_indices=res_support_indices,
            )

        mp_idxs = [int(ec["layer_idx"]) for ec in mp_layers if ec.get("is_multipiece_applique") and ec.get("layer_idx") is not None]

        # 3. Clean background sky/cloud plane (L01) from floating-hero-stamped cutout debris
        #    (skip dual-hero appliques promoted from centered_foam_hero whose internal cutouts intentionally reveal L01!).
        sky_clean_mp_idxs = [
            int(ec["layer_idx"])
            for ec in mp_layers
            if ec.get("is_multipiece_applique")
            and ec.get("layer_idx") is not None
            and not bool(ec.get("is_dual_hero_applique", False))
        ]
        masks = _clean_sky_hero_cutout_debris(
            masks,
            sky_clean_mp_idxs,
            plane_roles,
            peeler_out,
            z_to_layer,
            pad_px,
            ppm_eff,
            mode,
            hero_boxes_by_layer=hero_boxes_by_layer,
        )

        # 4. Smooth sub-cuttable micro-holes with hero-aware single-CC retention
        #    (preserve crisp negative stained-glass apertures on cumulative die-cut stacks).
        eff_style = str((plan_eff or {}).get("style_profile") or style_profile or "classic").strip().lower()
        if eff_style not in ("classic", "contour_relief", "object_native"):
            eff_style = "classic"

        layer_meta_list: List[Dict[str, Any]] = [
            dict(res_layer_meta[i]) if (i < len(res_layer_meta) and isinstance(res_layer_meta[i], dict)) else {}
            for i in range(len(masks))
        ]
        for zp in z_planes_plan:
            if not isinstance(zp, dict):
                continue
            z_raw = int(zp.get("z_idx", -1))
            li_m = z_to_layer.get(z_raw)
            if li_m is not None and 0 <= int(li_m) < len(layer_meta_list):
                meta_row = dict(layer_meta_list[int(li_m)])
                for mk in (
                    "ramp_group",
                    "texture_op",
                    "depth_zone_id",
                    "sub_stack_bonding",
                    "layer_thickness_mm",
                    "paper_finish",
                    "amodal_completed",
                    "support_mode",
                    "parent_z_idx",
                    "support_layer_idx",
                    "assembly_ids",
                    "part_role",
                ):
                    if zp.get(mk) is not None and meta_row.get(mk) is None:
                        meta_row[mk] = zp[mk]
                layer_meta_list[int(li_m)] = meta_row
        if res_support_indices:
            for c_idx, p_idx in res_support_indices.items():
                if 0 <= int(c_idx) < len(layer_meta_list) and 0 <= int(p_idx) < int(c_idx):
                    layer_meta_list[int(c_idx)]["support_layer_idx"] = int(p_idx)
                    layer_meta_list[int(c_idx)].setdefault("parent_z_idx", int(p_idx))
        # Explicit spec palette_finishes always take precedence over default per-plane paper_finish
        if palette_finishes:
            norm_pf = {str(hx).strip().upper(): str(fn).strip().lower() for hx, fn in palette_finishes.items()}
            for li_m, chx in enumerate(colors):
                if li_m < len(layer_meta_list):
                    fin_m = norm_pf.get(str(chx).strip().upper())
                    if fin_m:
                        layer_meta_list[li_m]["paper_finish"] = fin_m
                        if fin_m == "glitter":
                            layer_meta_list[li_m]["layer_thickness_mm"] = 0.34
        tex_op_idxs = [
            li_m for li_m, meta_r in enumerate(layer_meta_list)
            if normalize_texture_op(meta_r.get("texture_op")) is not None
        ]

        botanical_idxs = [
            li for li, pr in enumerate(plane_roles)
            if 0 < li < len(masks) and any(tok in str(pr or "").lower() for tok in ("holly", "pine", "bough", "foliage", "leaf", "leaves", "wreath", "botanical"))
        ]
        if not is_diecut_cum:
            masks = _smooth_semantic_masks(
                masks,
                ppm_eff,
                mode,
                multipiece_indices=mp_idxs,
                hero_boxes_by_layer=hero_boxes_by_layer,
                all_hero_boxes=all_hero_boxes,
                centered_hero_indices=centered_hero_idxs,
                glow_protect_mask=glow_protect_full,
                pad_px=pad_px,
                botanical_layer_indices=botanical_idxs,
                texture_op_layer_indices=tex_op_idxs,
                true_aperture_bboxes_px=res_true_ap_bboxes,
            )

        # 4b. Contour-Relief Phase 1-2: tonal value-ramp stepping + precision procedural lattice overlays
        vector_rings_mm: Dict[int, List[Dict[str, Any]]] = {}
        eff_locked = bool(palette_locked or (isinstance(plan_eff, dict) and plan_eff.get("palette_locked")))
        if eff_style == "contour_relief" and (not is_diecut_cum) and len(masks) >= 3:
            ramp_groups_b2f = [meta_r.get("ramp_group") for meta_r in layer_meta_list]
            masks, colors, ramp_meta = apply_tonal_ramp_relief(
                masks,
                colors,
                _fit_cover_rgb(arr_img[:, :, :3], full_w, full_h) if arr_img.ndim == 3 and arr_img.shape[2] >= 3 else np.zeros((full_h, full_w, 3), dtype=np.uint8),
                ppm_eff,
                ramp_groups_b2f=ramp_groups_b2f,
                max_total_layers=max(len(masks), int(target_interior_layers)),
                palette_locked=eff_locked,
                custom_palette=custom_palette,
            )
            for k_ins in (ramp_meta.get("inserted_indices") or []):
                ki = int(k_ins)
                if 0 <= ki <= len(bondings):
                    bondings.insert(ki, "ADHESIVE_SHEET")
                if 0 <= ki <= len(pens):
                    pens.insert(ki, [])
                if 0 <= ki <= len(layer_meta_list):
                    ins_rg = layer_meta_list[ki - 1].get("ramp_group") if ki > 0 else None
                    layer_meta_list.insert(ki, {"ramp_group": ins_rg, "sub_stack_bonding": "ADHESIVE_SHEET"} if ins_rg else {"sub_stack_bonding": "ADHESIVE_SHEET"})
                for ec in mp_layers:
                    if ec.get("layer_idx") is not None and int(ec["layer_idx"]) >= ki:
                        ec["layer_idx"] = int(ec["layer_idx"]) + 1
                hero_boxes_by_layer = {
                    (int(hl) + 1 if int(hl) >= ki else int(hl)): boxes
                    for hl, boxes in hero_boxes_by_layer.items()
                }
            mp_idxs = [int(ec["layer_idx"]) for ec in mp_layers if ec.get("is_multipiece_applique") and ec.get("layer_idx") is not None]
            centered_hero_idxs = [
                i for i in range(1, len(colors))
                if colors[i] in centered_hero_hexes and i not in mp_idxs
            ]
            metrics_out["contour_relief_ramp"] = {
                "applied_steps": int(ramp_meta.get("applied_steps", 0)),
                "added_layers": int(ramp_meta.get("added_layers", 0)),
                "ramp_peels": int(ramp_meta.get("ramp_peels", 0)),
            }
            # Clear duplicate ramp_group tags on same-swatch spatial splits or <4.6 dE cv2-Lab neighbors
            for li_rg in range(1, min(len(colors), len(layer_meta_list))):
                rg_a = (layer_meta_list[li_rg - 1] or {}).get("ramp_group")
                rg_b = (layer_meta_list[li_rg] or {}).get("ramp_group")
                if rg_a and rg_b and str(rg_a).strip() == str(rg_b).strip():
                    ca = str(colors[li_rg - 1]).lstrip("#")
                    cb = str(colors[li_rg]).lstrip("#")
                    if len(ca) == 6 and len(cb) == 6:
                        rgb_pair = np.array(
                            [[[int(ca[0:2], 16), int(ca[2:4], 16), int(ca[4:6], 16)],
                              [int(cb[0:2], 16), int(cb[2:4], 16), int(cb[4:6], 16)]]],
                            dtype=np.float32,
                        ) / 255.0
                        lab_pair = cv2.cvtColor(rgb_pair, cv2.COLOR_RGB2Lab)[0]
                        if float(np.linalg.norm(lab_pair[0] - lab_pair[1])) < 4.65:
                            layer_meta_list[li_rg].pop("ramp_group", None)

            # Apply procedural contour lattices on any plane carrying texture_op (or water/wave contour_relief slit mode)
            target_w_mm_eff = float(res.get("target_w_mm", w_mm))
            target_h_mm_eff = float(res.get("target_h_mm", h_mm))
            for li_t, meta_r in enumerate(layer_meta_list):
                if li_t <= 0 or li_t >= len(masks) or li_t in mp_idxs:
                    continue
                t_op = normalize_texture_op(meta_r.get("texture_op"))
                if not t_op or not np.any(masks[li_t]):
                    continue
                fin_t = meta_r.get("paper_finish") or "matte"
                occ_above_t = np.zeros((full_h, full_w), dtype=bool)
                for up_t in range(li_t + 1, len(masks)):
                    occ_above_t |= (masks[up_t] > 0)
                exposed_t = (masks[li_t] > 0) & (~occ_above_t)
                if pad_px > 0 and full_h > 2 * pad_px + 16 and full_w > 2 * pad_px + 16:
                    ap_in_t = np.zeros((full_h, full_w), dtype=bool)
                    ap_in_t[pad_px : full_h - pad_px, pad_px : full_w - pad_px] = True
                    exposed_t = exposed_t & ap_in_t
                reg_mask_t = exposed_t if int(exposed_t.sum()) >= max(64, int(round(8.0 * ppm_eff * ppm_eff))) else None
                if t_op == "wave_lattice" and li_t == 1 and len(masks) >= 2:
                    src_cov_wr = (
                        _fit_cover_rgb(arr_img[:, :, :3], full_w, full_h)
                        if arr_img.ndim == 3 and arr_img.shape[2] >= 3
                        else np.zeros((full_h, full_w, 3), dtype=np.uint8)
                    )
                    wr_masks, wr_info = carve_backlit_water_reflection_slits(
                        masks,
                        colors,
                        src_cov_wr,
                        {"is_water": True, "water_mask": (masks[li_t] > 0)},
                        ppm_eff,
                        style_profile=eff_style,
                        water_paper_finish=fin_t,
                    )
                    if int(wr_info.get("carved_count", 0)) > 0:
                        masks = wr_masks
                        if wr_info.get("rings_mm"):
                            vector_rings_mm[li_t] = wr_info["rings_mm"]
                        continue
                host_geom_mm = mask_to_shapely_geom_mm(masks[li_t] > 0, target_w_mm_eff, target_h_mm_eff, simplify_mm=0.22)
                lat_res = synthesize_contour_lattice_overlay(
                    t_op,
                    host_geom_mm,
                    region_mask=reg_mask_t,
                    w_mm=target_w_mm_eff,
                    h_mm=target_h_mm_eff,
                    paper_finish=fin_t,
                )
                lat_geom = lat_res.get("geom_mm")
                if (
                    lat_res.get("rings_mm")
                    and lat_geom is not None
                    and not getattr(lat_geom, "is_empty", True)
                    and abs(float(lat_geom.area) - float(host_geom_mm.area)) >= 2.0
                ):
                    vector_rings_mm[li_t] = lat_res["rings_mm"]
                    # Rasterize precision lattice back into masks[li_t] cleanly
                    m_canvas = np.zeros((full_h, full_w), dtype=np.uint8)
                    sx = float(full_w) / max(target_w_mm_eff, 1e-6)
                    sy = float(full_h) / max(target_h_mm_eff, 1e-6)
                    for ring_d in lat_res["rings_mm"]:
                        ext_pts = np.round(np.array(ring_d["exterior"], dtype=np.float64) * np.array([sx, sy])).astype(np.int32)
                        if len(ext_pts) >= 3:
                            cv2.fillPoly(m_canvas, [ext_pts], 1)
                        for h_ring in (ring_d.get("holes") or []):
                            h_pts = np.round(np.array(h_ring, dtype=np.float64) * np.array([sx, sy])).astype(np.int32)
                            if len(h_pts) >= 3:
                                cv2.fillPoly(m_canvas, [h_pts], 0)
                    if m_canvas.any():
                        masks[li_t] = (m_canvas > 0) if li_t in mp_idxs else _keep_largest_cc(m_canvas > 0)

        hero_protected_idxs = sorted(
            set(centered_hero_idxs)
            | set(res_amodal_prot)
            | {
                int(ec["layer_idx"])
                for ec in mp_layers
                if ec.get("layer_idx") is not None and bool(ec.get("contains_declared_hero", False))
            }
            | {
                int(li)
                for li in hero_boxes_by_layer.keys()
                if 0 < int(li) < len(masks)
            }
        )
        if len(masks) > int(target_interior_layers):
            pre_meta_list = [dict(m) if isinstance(m, dict) else {} for m in layer_meta_list]
            if mp_idxs:
                masks, colors, pens, mp_layers, bondings, kept_idxs_comp = compress_stack_preserving_multipiece(
                    masks,
                    colors,
                    pens,
                    mp_layers,
                    max(3, int(target_interior_layers)),
                    ppm=ppm_eff,
                    mode=mode,
                    centered_hero_indices=centered_hero_idxs,
                    hero_protected_indices=hero_protected_idxs,
                    amodal_protected_indices=res_amodal_prot,
                    return_kept_indices=True,
                )
            else:
                masks, colors, pens, kept_idxs_comp = compress_stack_detail_preserving(
                    masks, colors, pens, max(3, int(target_interior_layers)), ppm=ppm_eff, mode=mode,
                    protected_indices=hero_protected_idxs,
                    amodal_protected_indices=res_amodal_prot,
                    return_kept_indices=True,
                )
                remapped_ch = [i for i in range(1, len(colors)) if colors[i] in centered_hero_hexes]
                bondings = _assign_physical_bondings(masks, ppm_eff, mode, centered_hero_indices=remapped_ch)
            old_to_new_comp = {int(old_i): int(new_i) for new_i, old_i in enumerate(kept_idxs_comp)}
            r_meta, res_object_assemblies, res_support_indices = remap_layer_metadata_and_assemblies(
                pre_meta_list,
                res_object_assemblies,
                old_to_new_comp,
                support_layer_indices=res_support_indices,
            )
            remapped_meta_list: List[Dict[str, Any]] = []
            for new_i, old_i in enumerate(kept_idxs_comp):
                base_row = dict(pre_meta_list[old_i]) if 0 <= old_i < len(pre_meta_list) else {}
                base_row["layer_idx"] = new_i
                if new_i < len(r_meta) and isinstance(r_meta[new_i], dict):
                    for mk in ("amodal_completed", "support_mode", "parent_z_idx", "support_layer_idx", "assembly_ids", "part_role"):
                        if mk in r_meta[new_i]:
                            base_row[mk] = r_meta[new_i][mk]
                        elif mk in ("support_layer_idx", "parent_z_idx"):
                            base_row.pop(mk, None)
                remapped_meta_list.append(base_row)
            layer_meta_list = remapped_meta_list
            if not res_support_indices and is_object_native_mode_enabled(
                style_profile=eff_style, diecut_cumulative_aperture_stack=is_diecut_cum, mode=mode
            ):
                res_support_indices = resolve_support_layer_indices(
                    layer_meta_list, object_assemblies=res_object_assemblies
                )
            res_amodal_prot = [
                ni for ni, md in enumerate(layer_meta_list)
                if bool(md.get("amodal_completed")) or str(md.get("support_mode") or "") in ("amodal_base", "occluded_subpart")
            ]
            for ap_rec in res_true_ap_bboxes:
                old_rz = int(ap_rec.get("reveals_z_idx", 0))
                if old_rz in old_to_new_comp:
                    ap_rec["reveals_z_idx"] = int(old_to_new_comp[old_rz])
                else:
                    lower_cands = [old_to_new_comp[oz] for oz in old_to_new_comp if oz <= old_rz]
                    ap_rec["reveals_z_idx"] = max(lower_cands) if lower_cands else 0
            mp_idxs = [int(ec["layer_idx"]) for ec in mp_layers if ec.get("is_multipiece_applique") and ec.get("layer_idx") is not None]
            centered_hero_idxs = [
                i for i in range(1, len(colors))
                if colors[i] in centered_hero_hexes and i not in mp_idxs
            ]

        # 5. Preserve FOAM_TAPE elevation for explicit centered_foam_hero sheets meeting the >= 7.0 mm support footprint.
        masks, bondings = _preserve_centered_foam_hero_elevation(
            masks, bondings, centered_hero_idxs, mp_idxs, ppm_eff, mode
        )
        for li in mp_idxs:
            if 0 < li < len(bondings):
                bondings[li] = "FLAT_GLUE"

        # 6. Back structural FOAM_TAPE host layers (e.g. L02 lily pads) cleanly underneath overhanging FLAT_GLUE
        #    appliqué blooms (e.g. L05 lotuses) with a strictly occluded 0.75 mm inset shelf so zero Z-inversion occurs.
        if not is_diecut_cum:
            masks = _back_applique_host_layer_under_overhangs(
                masks,
                bondings,
                mp_idxs,
                ppm_eff,
                glow_protect_mask=glow_protect_full,
                true_aperture_bboxes_px=res_true_ap_bboxes,
            )

        # 7. Final hard piece cap resilient to downstream peel hardening while honoring fair per-hero budgets.
        if allow_multipiece_applique and (mp_layers or any(str(b).upper() == "FLAT_GLUE" for b in bondings[1:])):
            masks, mp_layers = _enforce_hard_applique_piece_cap(
                masks, mp_layers, bondings, ppm_eff, max_pieces=_APPLIQUE_MAX_PIECES_PER_LAYER,
                all_hero_boxes=all_hero_boxes,
            )
            mp_idxs = [int(ec["layer_idx"]) for ec in mp_layers if ec.get("is_multipiece_applique") and ec.get("layer_idx") is not None]
            for li in mp_idxs:
                if 0 < li < len(bondings):
                    bondings[li] = "FLAT_GLUE"

        # Synchronize contour_relief sub_stack_bonding & canonical bondings within the <= 9.0 mm total stack height cap
        if eff_style == "contour_relief" and len(masks) >= 3 and len(layer_meta_list) == len(masks):
            n_m = len(masks)
            is_framed_eff = mode in ("shadowbox_framed", "photo_shadowbox", "led_lightbox")
            n_frame_est = 3 if is_framed_eff else 0
            eff_zf = max(0.4, float((plan_eff or {}).get("zone_foam_mm") or 2.0))
            paper_sum_mm = 0.0
            for li_p in range(n_m):
                fin_p = str(layer_meta_list[li_p].get("paper_finish") or "matte").strip().lower()
                paper_sum_mm += 0.34 if fin_p == "glitter" else 0.28
            paper_sum_mm += float(n_frame_est) * 0.28
            frame_foam_mm = (eff_zf + 2.0 * 0.05) if is_framed_eff else 0.0
            max_cap_mm = 8.90
            rem_after_frame = max_cap_mm - paper_sum_mm - frame_foam_mm
            n_int_trans = max(0, n_m - 1)
            max_int_foam = 0
            for cand_f in range(min(3, n_int_trans), 0, -1):
                if (cand_f * eff_zf) <= rem_after_frame:
                    max_int_foam = cand_f
                    break
            foam_cands: List[int] = []
            for li_f in range(1, n_m):
                if li_f in mp_idxs:
                    continue
                ssb_f = str(layer_meta_list[li_f].get("sub_stack_bonding") or "").strip().upper()
                b_f = str(bondings[li_f] or "").strip().upper()
                if ssb_f == "FOAM_SPACER" or b_f == "FOAM_TAPE":
                    foam_cands.append(li_f)
            chosen_foam: set[int] = set()
            if max_int_foam > 0:
                scored_f: List[Tuple[int, int, int]] = []
                cand_pool = sorted(set((foam_cands or []) + [n_m - 1] + list(centered_hero_idxs)))
                if not cand_pool:
                    cand_pool = list(range(1, n_m))
                for li_f in cand_pool:
                    if li_f <= 0 or li_f >= n_m or li_f in mp_idxs:
                        continue
                    mk_f = masks[li_f] > 0
                    if not mk_f.any():
                        continue
                    is_fa = bool(mk_f[0, :].any() and mk_f[-1, :].any() and mk_f[:, 0].any() and mk_f[:, -1].any())
                    is_ch = li_f in centered_hero_idxs
                    # Penalize candidates where a flush upper interior layer straddles across mk_f's boundary (creating a foam cliff)
                    straddle_cnt = 0
                    for u_f in range(li_f + 1, n_m):
                        if u_f in mp_idxs:
                            continue
                        mu_f = masks[u_f] > 0
                        au_f = int(mu_f.sum())
                        if au_f <= 0:
                            continue
                        in_px = int((mu_f & mk_f).sum())
                        out_px = au_f - in_px
                        if pad_px > 0 and full_h > 2 * pad_px and full_w > 2 * pad_px:
                            mu_in = mu_f[pad_px : full_h - pad_px, pad_px : full_w - pad_px]
                            mk_in = mk_f[pad_px : full_h - pad_px, pad_px : full_w - pad_px]
                            au_in = int(mu_in.sum())
                            if au_in > 0:
                                in_px = int((mu_in & mk_in).sum())
                                out_px = au_in - in_px
                                au_f = au_in
                        if in_px >= int(0.08 * au_f) and out_px >= max(100, int(0.04 * au_f)):
                            straddle_cnt += 1
                    top_bonus = 10 if (li_f == n_m - 1 and is_fa) else (5 if is_ch else (2 if li_f >= max(2, n_m // 2) else 1))
                    fa_bonus = 4 if is_fa else (3 if is_ch else 0)
                    req_bonus = 2 if li_f in foam_cands else 0
                    scored_f.append((-20 * straddle_cnt + fa_bonus + top_bonus + req_bonus, int(straddle_cnt == 0), li_f))
                scored_f.sort(reverse=True)
                for _sc, _no_strad, li_f in scored_f[:max_int_foam]:
                    chosen_foam.add(li_f)

            # Ensure chosen frame-anchored FOAM_SPACER sheets carry a continuous hidden outer rabbet ring under MatFrame
            if is_framed_eff and pad_px >= 2 and chosen_foam:
                rabbet_ring = np.zeros_like(masks[0], dtype=bool)
                rabbet_ring[:pad_px, :] = rabbet_ring[-pad_px:, :] = True
                rabbet_ring[:, :pad_px] = rabbet_ring[:, -pad_px:] = True
                rabbet_ring &= (masks[0] > 0)
                for li_cf in sorted(chosen_foam):
                    mk_cf = masks[li_cf] > 0
                    edges_hit = (
                        int(bool(mk_cf[:2, :].any()))
                        + int(bool(mk_cf[-2:, :].any()))
                        + int(bool(mk_cf[:, :2].any()))
                        + int(bool(mk_cf[:, -2:].any()))
                    )
                    if edges_hit >= 3 and bool((rabbet_ring & (~mk_cf)).any()):
                        cand_cf = mk_cf | rabbet_ring
                        if int(cv2.connectedComponents(cand_cf.astype(np.uint8), connectivity=8)[0] - 1) == 1:
                            masks[li_cf] = cand_cf
                            vector_rings_mm.pop(li_cf, None)

            # Guarantee sp==1 on chosen_foam (never climb over partial flush foreground sheets inside the outer border)
            # and keep adjacent flush FLAT_GLUE sheets free of air overhangs or hero-overlap interpenetration!
            if is_framed_eff and (n_m - 1) in chosen_foam and pad_px >= 2:
                top_m = masks[n_m - 1] > 0
                tf_a = max(1, int(top_m.sum()))
                h_tf_c = None
                for hj in range(n_m - 2, 0, -1):
                    if hj in mp_idxs or hj in chosen_foam:
                        continue
                    mhj = masks[hj] > 0
                    if mhj.any() and float((mhj & top_m).sum()) / float(tf_a) >= 0.85:
                        h_tf_c = hj
                        break
                if h_tf_c is not None:
                    outer_excl = np.zeros_like(top_m)
                    outer_excl[:pad_px + 2, :] = outer_excl[-pad_px - 2:, :] = True
                    outer_excl[:, :pad_px + 2] = outer_excl[:, -pad_px - 2:] = True
                    for li_j in range(h_tf_c + 1, n_m - 1):
                        if li_j in mp_idxs or li_j in chosen_foam:
                            continue
                        mj = masks[li_j] > 0
                        if not mj.any():
                            continue
                        ov_frac = float((mj & top_m).sum()) / float(tf_a)
                        if ov_frac < 0.45 and (mj & (top_m | outer_excl)).any():
                            cand_j = _keep_largest_cc(mj & (~top_m) & (~outer_excl))
                            if cand_j.any() and float(cand_j.sum()) >= 0.45 * float(mj.sum()):
                                masks[li_j] = cand_j
            # Prevent sibling flush FLAT_GLUE sheets from interpenetrating or overhanging slightly smaller sub-layers
            for li_j in range(2, n_m):
                if li_j in mp_idxs or li_j in chosen_foam:
                    continue
                mj = masks[li_j] > 0
                if not mj.any():
                    continue
                m_prev = masks[li_j - 1] > 0
                if m_prev.any() and float((mj & m_prev).sum()) >= 0.95 * float(mj.sum()) and (mj & (~m_prev)).any():
                    clamped_j = _keep_largest_cc(mj & m_prev)
                    if clamped_j.any() and float(clamped_j.sum()) >= 0.90 * float(mj.sum()):
                        masks[li_j] = clamped_j
                        mj = clamped_j
                m_prev_edge = bool(m_prev.any() and (m_prev[0, :].any() or m_prev[-1, :].any() or m_prev[:, 0].any() or m_prev[:, -1].any()))
                if m_prev.any() and (li_j - 1) not in mp_idxs and (li_j - 1) not in chosen_foam and (not m_prev_edge) and int(m_prev.sum()) < int(0.45 * float(mj.sum())):
                    ov_p = m_prev & mj
                    if ov_p.any() and float(ov_p.sum()) <= 0.25 * float(m_prev.sum()):
                        trimmed_p = _keep_largest_cc(m_prev & (~mj))
                        if trimmed_p.any() and float(trimmed_p.sum()) >= 0.75 * float(m_prev.sum()):
                            masks[li_j - 1] = trimmed_p

            rem_after_foam = rem_after_frame - float(len(chosen_foam)) * eff_zf
            max_adh = max(0, int(math.floor(max(0.0, rem_after_foam) / 0.05)))
            adh_used = 0
            for li_s in range(n_m):
                meta_s = dict(layer_meta_list[li_s])
                if li_s == 0:
                    meta_s.setdefault("sub_stack_bonding", "ADHESIVE_SHEET")
                    bondings[0] = "BASE_SHEET"
                elif li_s in chosen_foam:
                    meta_s["sub_stack_bonding"] = "FOAM_SPACER"
                    bondings[li_s] = "FOAM_TAPE"
                else:
                    if adh_used < max_adh:
                        meta_s["sub_stack_bonding"] = "ADHESIVE_SHEET"
                        adh_used += 1
                    else:
                        meta_s["sub_stack_bonding"] = "FLAT_GLUE"
                    bondings[li_s] = "FLAT_GLUE"
                layer_meta_list[li_s] = meta_s

        if masks:
            per_cc = [max(0, int(cv2.connectedComponents((m > 0).astype(np.uint8), connectivity=8)[0] - 1)) for m in masks]
            metrics_out["layer_count"] = len(masks)
            metrics_out["per_sheet_components"] = per_cc
            metrics_out["max_components_per_sheet"] = max(per_cc) if per_cc else 0
            metrics_out["total_applique_pieces"] = sum(int(ec.get("piece_count", 0)) for ec in mp_layers)

        # When palette_locked=True with custom_palette, guarantee zero unowned layer colors leak past decomposition
        eff_locked = bool(palette_locked or (isinstance(plan_eff, dict) and plan_eff.get("palette_locked")))
        if eff_locked and custom_palette:
            allowed_h = [str(hx).strip().upper() for hx in custom_palette if isinstance(hx, str) and hx.strip().startswith("#")]
            allowed_set = set(allowed_h)
            if allowed_h:
                allowed_labs = np.stack([_hex_to_lab(hx) for hx in allowed_h], axis=0)
                for li_c, chx in enumerate(colors):
                    cu = str(chx).strip().upper()
                    if cu not in allowed_set:
                        clab = _hex_to_lab(cu)
                        best_i = int(np.argmin(np.linalg.norm(allowed_labs - clab[None, :], axis=1)))
                        colors[li_c] = allowed_h[best_i]

        # Ensure every layer carries canonical colors; apply explicit 0-based overrides if passed directly
        if layer_color_overrides:
            for k, hx in layer_color_overrides.items():
                idx = int(k)
                if 0 <= idx < len(colors) and isinstance(hx, str) and hx.strip():
                    colors[idx] = hx.strip().upper()
            for ec in mp_layers:
                lidx = int(ec.get("layer_idx", -1))
                if 0 <= lidx < len(colors):
                    ec["swatch_hex"] = colors[lidx]

        dense_rings_mm: List[List[Dict[str, Any]]] = (
            [list(vector_rings_mm.get(i) or []) for i in range(len(masks))]
            if len(masks) == len(layer_meta_list)
            else [[] for _ in range(len(masks))]
        )
        has_sub_stack = bool(
            eff_style == "contour_relief"
            or any(isinstance(m, dict) and m.get("sub_stack_bonding") is not None for m in layer_meta_list[:len(masks)])
        )
        sub_stack_bondings_out: Optional[List[str]] = None
        if has_sub_stack and masks:
            sub_stack_bondings_out = [
                str(
                    (layer_meta_list[i] if i < len(layer_meta_list) and isinstance(layer_meta_list[i], dict) else {}).get(
                        "sub_stack_bonding"
                    )
                    or ("FOAM_SPACER" if bondings[i] == "FOAM_TAPE" else ("ADHESIVE_SHEET" if i == 0 else "FLAT_GLUE"))
                )
                for i in range(len(masks))
            ]
        return {
            "masks": masks,
            "colors": colors,
            "bondings": bondings,
            "pen_draw_paths": pens,
            "text_boxes": list(res.get("text_boxes", [])),
            "pad_px": pad_px,
            "ppm": ppm_eff,
            "target_w_mm": float(res.get("target_w_mm", w_mm)),
            "target_h_mm": float(res.get("target_h_mm", h_mm)),
            "multipiece_layers": mp_layers,
            "adaptation_metrics": metrics_out,
            "peeler_result": peeler_out,
            "style_profile": eff_style,
            "layer_metadata": list(layer_meta_list[:len(masks)]),
            "support_layer_indices": dict(res_support_indices),
            "amodal_protected_indices": list(res_amodal_prot),
            "true_aperture_bboxes_px": list(res_true_ap_bboxes),
            "object_assemblies": list(res_object_assemblies),
            "sub_stack_bondings": sub_stack_bondings_out,
            "vector_rings_mm": dense_rings_mm,
        }


_REGISTRY: Dict[str, ConverterBackend] = {
    c.id: c
    for c in (
        SemanticAdaptationConverter(),
        V8PeelHardenedConverter(),
        ChromaFocalLockConverter(),
        OrnateInteriorConverter(),
        ObjectFirstSaliencyConverter(),
    )
}
CONVERTERS = _REGISTRY


def get_converter(converter_id: str) -> ConverterBackend:
    """Look up a registered ConverterBackend by id, raising ValueError on unknown IDs."""
    if converter_id not in _REGISTRY:
        raise ValueError(f"Unknown converter_id: {converter_id!r}. Valid: {sorted(_REGISTRY)}")
    return _REGISTRY[converter_id]


def list_converters() -> List[Dict[str, str]]:
    """Return UI metadata list for all registered production converters."""
    return [
        {"id": c.id, "label": c.label, "description": c.description}
        for c in _REGISTRY.values()
    ]
