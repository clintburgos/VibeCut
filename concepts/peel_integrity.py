"""Own mat-peel structural hardening, ghost-layer pruning, and SVG-feedback fracture patching."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt

from contracts import (
    CONTOUR_MATTE_MIN_PEEL_NECK_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    VALID_STYLE_PROFILES,
    normalize_hex_color,
    normalize_palette_finishes,
)
from vendor.py.geom_ops import _keep_largest_cc
from vendor.py.peel_integrity_hardener import harden_stack_for_mat_peel


def _ap_open_mask_for_layer(
    shape_hw: Tuple[int, int],
    layer_idx: int,
    cur_mask: np.ndarray,
    true_aperture_bboxes_px: Optional[Sequence[Any]],
) -> Optional[np.ndarray]:
    if not true_aperture_bboxes_px:
        return None
    H, W = int(shape_hw[0]), int(shape_hw[1])
    ap_z: Optional[np.ndarray] = None
    for rec in true_aperture_bboxes_px:
        if isinstance(rec, dict):
            rz = int(rec.get("reveals_z_idx", 0))
            bpx = rec.get("bbox_px") if rec.get("bbox_px") is not None else rec.get("bbox")
            xyxy = str(rec.get("coord_order") or "").strip().lower() == "xyxy"
        elif isinstance(rec, (list, tuple)) and len(rec) == 4:
            rz = 0
            bpx = rec
            xyxy = False
        else:
            continue
        if int(layer_idx) <= rz or not isinstance(bpx, (list, tuple)) or len(bpx) != 4:
            continue
        try:
            vals = [int(round(float(v))) for v in bpx]
        except (TypeError, ValueError):
            continue
        if xyxy:
            x1, y1, x2, y2 = vals
        else:
            y1, x1, y2, x2 = vals
        rx1, ry1 = max(0, x1 - 1), max(0, y1 - 1)
        rx2, ry2 = min(W, x2 + 1), min(H, y2 + 1)
        if rx2 > rx1 and ry2 > ry1:
            if ap_z is None:
                ap_z = np.zeros((H, W), dtype=bool)
            ap_z[ry1:ry2, rx1:rx2] = True
    if ap_z is None:
        return None
    ap_open = ap_z & (~(cur_mask > 0))
    return ap_open if ap_open.any() else None


def _cushion_marginal_peel_pinches(
    masks: List[np.ndarray],
    bondings: List[str],
    ppm: float,
    min_neck_mm: float,
    protect_top_layers: int = 0,
    protect_bboxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    multipiece_layer_indices: Optional[List[int]] = None,
    glitter_layer_indices: Optional[List[int]] = None,
    style_profile: str = "classic",
    text_layer_idx: Optional[int] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[np.ndarray], int]:
    """Locally cushion residual pinch necks (<1.40mm classic / <1.15mm contour_relief) inside safe support envelopes."""
    eff_style = str(style_profile or "classic").strip().lower()
    min_thr = float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) if eff_style == "contour_relief" else 1.35
    if len(masks) < 2 or float(ppm) <= 0.0 or float(min_neck_mm) < min_thr:
        return masks, 0
    p = float(ppm)
    p2 = p * p
    out = [(m > 0).copy() for m in masks]
    H, W = out[0].shape
    base_sheet = out[0]
    mp_set = {int(i) for i in (multipiece_layer_indices or ()) if 0 <= int(i) < len(out)}
    glitter_set = {int(i) for i in (glitter_layer_indices or ()) if 0 <= int(i) < len(out)}
    end_idx = max(1, len(out) - max(0, int(protect_top_layers)))

    prot = np.zeros((H, W), dtype=bool)
    for bx1, by1, bx2, by2 in (protect_bboxes_px or []):
        x1, y1 = max(0, int(bx1) - 2), max(0, int(by1) - 2)
        x2, y2 = min(W, int(bx2) + 2), min(H, int(by2) + 2)
        if x2 > x1 and y2 > y1:
            prot[y1:y2, x1:x2] = True

    k_3x3 = np.ones((3, 3), dtype=np.uint8)
    is_gentle_neck = float(min_neck_mm) >= 1.58
    base_half_mm = (
        0.5 * float(min_neck_mm)
        if is_gentle_neck
        else (0.575 if eff_style == "contour_relief" else 0.70)
    )
    r_adv = max(1, int(round(base_half_mm * p)))
    k_adv = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_adv + 1, 2 * r_adv + 1))
    is_framed = bool(base_sheet[0, 0] and base_sheet[0, -1] and base_sheet[-1, 0] and base_sheet[-1, -1])

    occ_above: List[np.ndarray] = [np.zeros((H, W), dtype=bool)] * len(out)
    run_occ = np.zeros((H, W), dtype=bool)
    for i in range(len(out) - 1, -1, -1):
        occ_above[i] = run_occ.copy()
        run_occ = run_occ | out[i]

    healed = 0
    for i in range(1, end_idx):
        if i in mp_set or (text_layer_idx is not None and i == int(text_layer_idx)):
            continue
        m_cur = out[i].copy()
        if not m_cur.any():
            continue
        n_cc0 = int(cv2.connectedComponents(m_cur.astype(np.uint8), connectivity=8)[0] - 1)
        if n_cc0 != 1:
            continue

        orig_holes = binary_fill_holes(m_cur) & (~m_cur)
        hole_recs: List[Tuple[np.ndarray, int]] = []
        if orig_holes.any():
            nh, cch, sth, _ = cv2.connectedComponentsWithStats(orig_holes.astype(np.uint8), connectivity=8)
            min_h_px = int(round(4.0 * p2))
            for lb in range(1, nh):
                ha = int(sth[lb, cv2.CC_STAT_AREA])
                if ha >= min_h_px:
                    hole_recs.append((cch == lb, ha))

        eff_prot = prot & (~occ_above[i])
        ap_open_i = _ap_open_mask_for_layer((H, W), i, m_cur, true_aperture_bboxes_px)
        if ap_open_i is not None:
            eff_prot = eff_prot | ap_open_i
        support_env = (out[i - 1] | m_cur) & base_sheet
        hidden_env = base_sheet & occ_above[i] & (~eff_prot)
        vis_env = support_env & (~eff_prot)
        is_foam_layer = (i < len(bondings) and str(bondings[i]) == "FOAM_TAPE")

        max_iters_c = 6 if is_gentle_neck else 3
        matte_floor = (
            max(float(min_neck_mm), 1.40)
            if is_gentle_neck
            else (float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) if eff_style == "contour_relief" else 1.40)
        )
        corners_px = ((0.0, 0.0), (float(W), 0.0), (0.0, float(H)), (float(W), float(H)))
        pin_lim_px = 9.0 * p

        for _it in range(max_iters_c):
            m_u8 = m_cur.astype(np.uint8)
            dt_px = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
            opened = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_adv) > 0
            n_open, cc_open, st_open, _ = cv2.connectedComponentsWithStats(opened.astype(np.uint8), connectivity=8)
            valid_open = {lb for lb in range(1, n_open) if float(st_open[lb, cv2.CC_STAT_AREA]) / p2 >= 1.5}

            valid_voids: set[int] = set()
            cc_void = None
            if is_gentle_neck:
                n_vd, cc_vd, st_vd, cent_vd = cv2.connectedComponentsWithStats((~m_cur).astype(np.uint8), connectivity=4)
                if n_vd > 2:
                    cc_void = cc_vd
                    for vlb in range(1, n_vd):
                        va_mm2 = float(st_vd[vlb, cv2.CC_STAT_AREA]) / p2
                        if va_mm2 < 0.25:
                            continue
                        vx0 = int(st_vd[vlb, cv2.CC_STAT_LEFT])
                        vy0 = int(st_vd[vlb, cv2.CC_STAT_TOP])
                        vw0 = int(st_vd[vlb, cv2.CC_STAT_WIDTH])
                        vh0 = int(st_vd[vlb, cv2.CC_STAT_HEIGHT])
                        is_interior_v = vx0 > 0 and vy0 > 0 and (vx0 + vw0) < W and (vy0 + vh0) < H
                        if is_interior_v and va_mm2 <= 5.5:
                            vcx, vcy = float(cent_vd[vlb, 0]), float(cent_vd[vlb, 1])
                            if any(np.hypot(vcx - kx, vcy - ky) <= pin_lim_px for kx, ky in corners_px):
                                continue
                        valid_voids.add(vlb)

            if len(valid_open) <= n_cc0 and len(valid_voids) < 2:
                break
            pinch_zone = m_cur & (~opened)
            if not pinch_zone.any():
                break
            n_pz, cc_pz = cv2.connectedComponents(pinch_zone.astype(np.uint8), connectivity=8)
            necks_to_widen = np.zeros((H, W), dtype=np.uint8)
            target_w_mm = max(matte_floor, GLITTER_MIN_PEEL_NECK_MM if i in glitter_set else 0.0)
            for plb in range(1, n_pz):
                pmask = cc_pz == plb
                touch = cv2.dilate(pmask.astype(np.uint8), k_3x3) > 0
                is_fg_bridge = len(set(np.unique(cc_open[touch])) & valid_open) >= 2
                is_void_wall = (
                    cc_void is not None
                    and len(valid_voids) >= 2
                    and len(set(np.unique(cc_void[touch])) & valid_voids) >= 2
                )
                if is_fg_bridge or is_void_wall:
                    if is_void_wall or float(2.0 * dt_px[pmask].max() / p) < target_w_mm:
                        necks_to_widen[pmask] = 1
            if not necks_to_widen.any():
                break
            dil1 = (cv2.dilate(necks_to_widen, k_3x3) > 0) & (~m_cur)
            add_hid = dil1 & hidden_env
            add_vis = dil1 & vis_env
            if add_hid.any():
                add_px = add_hid
            elif add_vis.any():
                add_px = add_vis
            elif (is_framed and is_foam_layer) or is_gentle_neck:
                add_px = dil1 & base_sheet & (~eff_prot)
            else:
                break
            if hole_recs:
                safe_add = add_px.copy()
                for hmask, harea in hole_recs:
                    rem = int((hmask & (~(m_cur | safe_add))).sum())
                    if rem < int(0.75 * harea):
                        safe_add &= (~hmask)
                add_px = safe_add
            if not add_px.any():
                break
            cand = m_cur | add_px
            if int(cv2.connectedComponents(cand.astype(np.uint8), connectivity=8)[0] - 1) != n_cc0:
                break
            if not np.any(cand ^ out[i - 1]):
                break
            if i + 1 < len(out) and not np.any(cand ^ out[i + 1]):
                break
            m_cur = cand
            healed += 1
        out[i] = m_cur
    return out, healed


def harden_stack(
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    ppm: float,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    min_neck_mm: float = 1.52,
    protect_top_layers: int = 0,
    protect_bboxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    multipiece_layer_indices: Optional[List[int]] = None,
    hero_bboxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    text_layer_idx: Optional[int] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    style_profile: str = "classic",
    support_layer_indices: Optional[Dict[int, int]] = None,
    amodal_protected_indices: Optional[Sequence[int]] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
    layer_metadata: Optional[Sequence[Dict[str, Any]]] = None,
    layer_meta: Optional[Sequence[Dict[str, Any]]] = None,
):
    """Prune un-handleable ghost layers and reinforce sub-threshold bridge necks inside base sheet."""
    eff_style = str(style_profile or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    norm_fin = normalize_palette_finishes(palette_finishes) if palette_finishes else None
    glitter_idxs: List[int] = []
    if norm_fin:
        for _gi, _gcol in enumerate(colors):
            try:
                _hx = normalize_hex_color(str(_gcol))
            except ValueError:
                continue
            if norm_fin.get(_hx) == "glitter":
                glitter_idxs.append(_gi)
    # Scope 1.15 mm matte peel tuning strictly to style_profile == "contour_relief" (classic stays 1.40 / 1.52 mm).
    if eff_style == "contour_relief":
        base_neck = min(float(min_neck_mm), float(CONTOUR_MATTE_MIN_PEEL_NECK_MM)) if float(min_neck_mm) >= 1.40 else max(float(min_neck_mm), float(CONTOUR_MATTE_MIN_PEEL_NECK_MM))
        neck_f = base_neck
        legacy_neck = base_neck
    else:
        neck_f = max(float(min_neck_mm), GLITTER_MIN_PEEL_NECK_MM) if glitter_idxs else float(min_neck_mm)
        legacy_neck = min(neck_f, 1.48) if (1.48 < neck_f < 1.58 and float(ppm) <= 6.5) else neck_f
    out_masks, out_colors, out_bondings, out_pens, hard_log = harden_stack_for_mat_peel(
        masks,
        colors,
        bondings,
        ppm,
        pen_draw_paths=pen_draw_paths,
        min_neck_mm=legacy_neck,
        min_layer_area_mm2=25.0,
        min_layer_max_w_mm=2.2,
        protect_top_layers=protect_top_layers,
        protect_bboxes_px=protect_bboxes_px,
        multipiece_layer_indices=multipiece_layer_indices,
        hero_bboxes_px=hero_bboxes_px,
        support_layer_indices=support_layer_indices,
        text_layer_idx=text_layer_idx,
        glitter_layer_indices=glitter_idxs,
        palette_finishes=norm_fin,
        style_profile=eff_style,
        amodal_protected_indices=amodal_protected_indices,
        true_aperture_bboxes_px=true_aperture_bboxes_px,
        layer_metadata=layer_metadata,
        layer_meta=layer_meta,
    )
    remapped_mp = (
        hard_log.get("multipiece_layer_indices")
        if isinstance(hard_log, dict) and "multipiece_layer_indices" in hard_log
        else multipiece_layer_indices
    )
    remapped_glitter: List[int] = []
    if norm_fin:
        for _gi, _gcol in enumerate(out_colors):
            try:
                _hx = normalize_hex_color(str(_gcol))
            except ValueError:
                continue
            if norm_fin.get(_hx) == "glitter":
                remapped_glitter.append(_gi)
    remapped_txt: Optional[int] = None
    kept_l = hard_log.get("kept_indices") if isinstance(hard_log, dict) else None
    if text_layer_idx is not None:
        if isinstance(kept_l, list):
            if int(text_layer_idx) in kept_l:
                remapped_txt = kept_l.index(int(text_layer_idx))
        elif len(out_masks) == len(masks) and 0 <= int(text_layer_idx) < len(out_masks):
            remapped_txt = int(text_layer_idx)
    remapped_true_ap: Optional[List[Any]] = None
    if true_aperture_bboxes_px:
        if isinstance(kept_l, list):
            o2n = {int(oi): int(ni) for ni, oi in enumerate(kept_l)}
            remapped_true_ap = []
            for ap_rec in true_aperture_bboxes_px:
                if isinstance(ap_rec, (list, tuple)) and len(ap_rec) == 4:
                    remapped_true_ap.append(tuple(ap_rec))
                    continue
                if not isinstance(ap_rec, dict):
                    continue
                ap_c = dict(ap_rec)
                orz = int(ap_c.get("reveals_z_idx", 0))
                if orz in o2n:
                    ap_c["reveals_z_idx"] = o2n[orz]
                else:
                    low = [o2n[o] for o in o2n if o <= orz]
                    ap_c["reveals_z_idx"] = max(low) if low else 0
                remapped_true_ap.append(ap_c)
        else:
            remapped_true_ap = [dict(r) if isinstance(r, dict) else r for r in true_aperture_bboxes_px]  # type: ignore[misc]
    out_masks, cushioned = _cushion_marginal_peel_pinches(
        out_masks,
        out_bondings,
        float(ppm),
        neck_f,
        protect_top_layers=protect_top_layers,
        protect_bboxes_px=protect_bboxes_px,
        multipiece_layer_indices=remapped_mp,
        glitter_layer_indices=remapped_glitter,
        style_profile=eff_style,
        text_layer_idx=remapped_txt,
        true_aperture_bboxes_px=remapped_true_ap,
    )
    if cushioned > 0 and isinstance(hard_log, dict):
        hard_log["reinforced_iterations"] = int(hard_log.get("reinforced_iterations", 0)) + int(cushioned)
    return out_masks, out_colors, out_bondings, out_pens, hard_log


def patch_svg_fractures(
    masks: List[np.ndarray],
    ppm: float,
    failing_layer_fragments: Dict[int, Any],
    protect_bboxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    pass_idx: int = 1,
    skip_top_layers: int = 0,
    is_led: bool = False,
    hero_bboxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    text_layer_idx: Optional[int] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[np.ndarray]:
    """Bridge post-Potrace detached SVG fragments back to their main core using exact EDT nearest pixels."""
    out = [m.copy() for m in masks]
    if not out or not failing_layer_fragments:
        return out
    max_patch_idx = len(out) - max(0, int(skip_top_layers))
    patchable_lidxs = []
    multipiece_lidxs = []
    for lidx in sorted(failing_layer_fragments.keys()):
        if lidx < 0 or lidx >= max_patch_idx:
            continue
        n_orig_cc = int(cv2.connectedComponentsWithStats((out[lidx] > 0).astype(np.uint8), connectivity=8)[0] - 1)
        if n_orig_cc < 1:
            continue
        if n_orig_cc > 1:
            multipiece_lidxs.append(lidx)
            continue
        if text_layer_idx is not None and int(lidx) == int(text_layer_idx):
            # Never run 2.2mm ring-web dilation across a validated 1-piece stencil typography plaque (plugs 'S'/'E' strokes!).
            continue
        patchable_lidxs.append(lidx)
    if not patchable_lidxs and not multipiece_lidxs:
        return out

    H, W = out[0].shape
    base_sheet = out[0]
    protect_zone = np.zeros((H, W), dtype=bool)
    for bx1, by1, bx2, by2 in (protect_bboxes_px or []):
        x1, y1 = max(0, int(bx1) - 2), max(0, int(by1) - 2)
        x2, y2 = min(W, int(bx2) + 2), min(H, int(by2) + 2)
        if x2 > x1 and y2 > y1:
            protect_zone[y1:y2, x1:x2] = True

    thick_px = max(6, int(round((2.6 + 0.7 * max(0, int(pass_idx) - 1)) * ppm)))
    pad_r = max(2, int(round((0.65 + 0.35 * max(0, int(pass_idx) - 1)) * ppm)))
    k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_r + 1, 2 * pad_r + 1))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.6 * ppm)) | 1),) * 2)

    hero_boxes_norm: List[Tuple[int, int, int, int]] = []
    hero_zone = np.zeros((H, W), dtype=bool)
    for bx1, by1, bx2, by2 in (hero_bboxes_px or []):
        x1, y1 = max(0, int(bx1)), max(0, int(by1))
        x2, y2 = min(W, int(bx2)), min(H, int(by2))
        if x2 > x1 and y2 > y1:
            hero_boxes_norm.append((x1, y1, x2, y2))
            hero_zone[y1:y2, x1:x2] = True

    # Per-component multi-piece healing (never bridges separate islands into a blob!)
    for lidx in multipiece_lidxs:
        is_text_l = text_layer_idx is not None and int(lidx) == int(text_layer_idx)
        m_orig = (out[lidx] > 0).astype(np.uint8)
        occ_above = np.zeros((H, W), dtype=bool)
        for j in range(lidx + 1, len(out)):
            occ_above |= (out[j] > 0)
        eff_protect = protect_zone & (~occ_above)
        ap_open_mp = _ap_open_mask_for_layer((H, W), lidx, m_orig > 0, true_aperture_bboxes_px)
        if ap_open_mp is not None:
            eff_protect = eff_protect | ap_open_mp
        allowed = (base_sheet > 0) & (~eff_protect)
        r_mp = max(2, int(round((0.60 + 0.12 * max(0, int(pass_idx) - 1)) * float(ppm))))
        k_mp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_mp + 1, 2 * r_mp + 1))
        r_mp_pinch = max(1, int(round(0.58 * float(ppm))))
        k_mp_pinch = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_mp_pinch + 1, 2 * r_mp_pinch + 1))
        k_3x3_mp = np.ones((3, 3), dtype=np.uint8)
        n_cc, lab_cc, st_cc, _ = cv2.connectedComponentsWithStats(m_orig, connectivity=8)
        healed_mp = np.zeros((H, W), dtype=bool)
        largest_lbl = 1
        largest_area = -1
        p2_mp = max(float(ppm) * float(ppm), 1e-6)
        min_hole_fill_mm2 = 1.15 if is_text_l else 2.0
        frag_zone_mp = np.zeros((H, W), dtype=bool)
        frag_entry_mp = failing_layer_fragments.get(lidx)
        if isinstance(frag_entry_mp, (tuple, list)) and len(frag_entry_mp) >= 2 and isinstance(frag_entry_mp[1], list):
            for fg_m in frag_entry_mp[1]:
                if isinstance(fg_m, np.ndarray) and fg_m.ndim == 2 and fg_m.any():
                    fg_r = (
                        cv2.resize((fg_m > 0).astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                        if fg_m.shape != (H, W)
                        else (fg_m > 0)
                    )
                    frag_zone_mp |= cv2.dilate(fg_r.astype(np.uint8), np.ones((7, 7), dtype=np.uint8)) > 0

        for ci in range(1, n_cc):
            a_px = int(st_cc[ci, cv2.CC_STAT_AREA])
            if a_px > largest_area:
                largest_area = a_px
                largest_lbl = ci
            cm = (lab_cc == ci).astype(np.uint8)
            area_cm = float(a_px) / p2_mp
            max_w_cm = 2.0 * float(cv2.distanceTransform(cm, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
            in_hero_cm = bool(hero_zone.any() and ((cm > 0) & hero_zone).any())
            # Leave components completely outside the reported failing fragment/web zone 100% untouched!
            if frag_zone_mp.any() and area_cm >= 1.40 and max_w_cm >= 1.15 and not bool(((cm > 0) & frag_zone_mp).any()):
                healed_mp |= (cm > 0) & allowed
                continue
            # Text layer punctuation exemption: preserve dots >= 1.40 mm^2 and >= 1.20 mm wide verbatim
            if is_text_l and area_cm >= 1.40 and max_w_cm >= 1.20:
                op_chk_t = cv2.morphologyEx(cm, cv2.MORPH_OPEN, k_mp_pinch)
                if int(cv2.connectedComponents(op_chk_t, connectivity=8)[0] - 1) <= 1:
                    healed_mp |= (cm > 0) & allowed
                    continue
            # Concave spoked motif / antler / snowflake protection: only widen genuinely failing < 1.18 mm arms locally!
            cnts_cm, _ = cv2.findContours(cm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            sol_cm = 1.0
            if cnts_cm:
                pts_cm = np.vstack(cnts_cm) if len(cnts_cm) > 1 else cnts_cm[0]
                hull_cm = float(cv2.contourArea(cv2.convexHull(pts_cm)))
                if hull_cm > 1.0:
                    sol_cm = float(a_px) / hull_cm
            if (not is_text_l) and sol_cm <= 0.68 and area_cm >= 4.0 and max_w_cm >= 1.00:
                sp_u8 = cm.copy()
                r_sp_tgt = 0.50 * 1.18 * float(ppm)
                excl_sp = (cv2.dilate(healed_mp.astype(np.uint8), k_3x3_mp) > 0) if healed_mp.any() else None
                sol_max_sp = min(0.76, max(sol_cm + 0.18, 0.70)) if sol_cm <= 0.65 else (sol_cm + 0.08)
                for _sp_it in range(2):
                    dt_sp = cv2.distanceTransform(np.pad(sp_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1]
                    thin_sp = (sp_u8 > 0) & (dt_sp < r_sp_tgt)
                    if frag_zone_mp.any():
                        thin_sp &= frag_zone_mp
                    if not thin_sp.any():
                        break
                    add_sp = (cv2.dilate(thin_sp.astype(np.uint8), k_3x3_mp) > 0) & (sp_u8 == 0) & allowed
                    if excl_sp is not None:
                        add_sp &= ~excl_sp
                    if not add_sp.any():
                        break
                    cand_sp = sp_u8.copy()
                    cand_sp[add_sp] = 1
                    cnts_c, _ = cv2.findContours(cand_sp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    sol_c_sp = sol_cm
                    if cnts_c:
                        pts_c = np.vstack(cnts_c) if len(cnts_c) > 1 else cnts_c[0]
                        hc_a = float(cv2.contourArea(cv2.convexHull(pts_c)))
                        if hc_a > 1.0:
                            sol_c_sp = float(cv2.countNonZero(cand_sp)) / hc_a
                    if sol_c_sp > sol_max_sp:
                        break
                    sp_u8 = cand_sp
                healed_mp |= (sp_u8 > 0) & allowed
                continue
            # Preserve intact crisp shapes verbatim when zero < 1.18 mm pinches exist; else heal pinches locally!
            if area_cm >= 4.0 and max_w_cm >= 1.25:
                op_h = cv2.morphologyEx(cm, cv2.MORPH_OPEN, k_mp_pinch)
                n_oh = int(cv2.connectedComponents(op_h, connectivity=8)[0] - 1)
                if n_oh <= 1 and op_h.any():
                    healed_mp |= (cm > 0) & allowed
                    continue
                if n_oh > 1:
                    pinch_h = (cm > 0) & (op_h == 0)
                    # Never fill intentional interior cutouts (>= min_hole_fill_mm2) when thickening thin bridge ribs
                    inv_cm = (cm == 0).astype(np.uint8)
                    nh_cm, lab_h_cm, st_h_cm, _ = cv2.connectedComponentsWithStats(inv_cm, connectivity=4)
                    prot_holes = np.zeros((H, W), dtype=bool)
                    for hi_cm in range(1, nh_cm):
                        if (
                            st_h_cm[hi_cm, cv2.CC_STAT_LEFT] == 0
                            or st_h_cm[hi_cm, cv2.CC_STAT_TOP] == 0
                            or (st_h_cm[hi_cm, cv2.CC_STAT_LEFT] + st_h_cm[hi_cm, cv2.CC_STAT_WIDTH]) >= W
                            or (st_h_cm[hi_cm, cv2.CC_STAT_TOP] + st_h_cm[hi_cm, cv2.CC_STAT_HEIGHT]) >= H
                        ):
                            continue
                        if float(st_h_cm[hi_cm, cv2.CC_STAT_AREA]) / p2_mp >= min_hole_fill_mm2:
                            prot_holes |= (lab_h_cm == hi_cm)
                    thick_h = (cm > 0) | ((cv2.dilate(pinch_h.astype(np.uint8), k_3x3_mp) > 0) & allowed & (~prot_holes))
                    if healed_mp.any():
                        excl_other = cv2.dilate(healed_mp.astype(np.uint8), k_3x3_mp) > 0
                        thick_h &= ~excl_other
                    if thick_h.any():
                        healed_mp |= thick_h & allowed
                        continue
            opened = cv2.morphologyEx(cm, cv2.MORPH_OPEN, k_mp)
            if not opened.any():
                continue
            # Fill enclosed pinholes < 2.0 mm^2 (or < 1.15 mm^2 on text layers to preserve letter counters!)
            inv = (opened == 0).astype(np.uint8)
            n_h, lab_h, st_h, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
            filled = opened.copy()
            for hi in range(1, n_h):
                if (
                    st_h[hi, cv2.CC_STAT_LEFT] == 0
                    or st_h[hi, cv2.CC_STAT_TOP] == 0
                    or (st_h[hi, cv2.CC_STAT_LEFT] + st_h[hi, cv2.CC_STAT_WIDTH]) >= W
                    or (st_h[hi, cv2.CC_STAT_TOP] + st_h[hi, cv2.CC_STAT_HEIGHT]) >= H
                ):
                    continue
                h_mm2 = float(st_h[hi, cv2.CC_STAT_AREA]) / p2_mp
                if h_mm2 < min_hole_fill_mm2:
                    filled[lab_h == hi] = 1
            # Keep only sub-pieces meeting peel-safe area and minimum width
            min_sub_a = 1.40 if is_text_l else (4.0 if in_hero_cm else 6.2)
            min_sub_w = 1.20 if is_text_l else (1.35 if in_hero_cm else 1.90)
            n_sub, lab_sub, st_sub, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
            for si in range(1, n_sub):
                sub_m = (lab_sub == si).astype(np.uint8)
                sub_area_mm2 = float(st_sub[si, cv2.CC_STAT_AREA]) / p2_mp
                if sub_area_mm2 < min_sub_a:
                    continue
                max_w_mm = 2.0 * float(cv2.distanceTransform(sub_m, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                if max_w_mm >= min_sub_w:
                    healed_mp |= (sub_m > 0) & allowed
        if not healed_mp.any() and n_cc > 1:
            # Fallback: thicken largest original component inside allowed until peel-safe
            fb_u8 = (lab_cc == largest_lbl).astype(np.uint8)
            k_step = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            for _ in range(12):
                area_fb = float(fb_u8.sum()) / p2_mp
                max_w_fb = 2.0 * float(cv2.distanceTransform(fb_u8, cv2.DIST_L2, 5).max()) / max(float(ppm), 1e-6)
                if area_fb >= 8.0 and max_w_fb >= 2.2:
                    break
                nxt = ((cv2.dilate(fb_u8, k_step) > 0) & allowed).astype(np.uint8)
                if not np.any(nxt ^ fb_u8):
                    break
                fb_u8 = nxt
            fb_open = cv2.morphologyEx(fb_u8, cv2.MORPH_OPEN, k_mp)
            healed_mp = ((fb_open if fb_open.any() else fb_u8) > 0) & allowed
        # Per-hero IoU >= 0.85 rollback guard: if multi-piece healing eroded a hero silhouette below 0.85 IoU,
        # restore the hero region and thicken only < 1.05 mm pinch points locally!
        if healed_mp.any() and hero_boxes_norm:
            orig_b = m_orig > 0
            for x1, y1, x2, y2 in hero_boxes_norm:
                b_roi = orig_b[y1:y2, x1:x2]
                if int(b_roi.sum()) < 25:
                    continue
                a_roi = healed_mp[y1:y2, x1:x2]
                union_px = int((b_roi | a_roi).sum())
                iou_h = float((b_roi & a_roi).sum()) / float(max(union_px, 1))
                if iou_h < 0.85:
                    healed_mp[y1:y2, x1:x2] = b_roi & allowed[y1:y2, x1:x2]
        if healed_mp.any():
            out[lidx] = healed_mp

    for lidx in patchable_lidxs:
        main_svg, frag_list = failing_layer_fragments[lidx]
        n_orig_cc = 1
        m_u8 = out[lidx].astype(np.uint8)
        occ_above = np.zeros((H, W), dtype=bool)
        for j in range(lidx + 1, len(out)):
            occ_above |= (out[j] > 0)
        # Only protect text pixels where layer lidx is actually visible; hidden backing under a higher text host can bridge safely!
        eff_protect = protect_zone & (~occ_above)
        ap_open_l = _ap_open_mask_for_layer((H, W), lidx, m_u8 > 0, true_aperture_bboxes_px)
        if ap_open_l is not None:
            eff_protect = eff_protect | ap_open_l
        main_r = cv2.resize(main_svg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
        main_target = (main_r & (~eff_protect)) if (main_r & (~eff_protect)).any() else main_r
        if not main_target.any():
            continue
        dist_m, nearest_idx = distance_transform_edt(~main_target, return_indices=True)
        # Stay inside supporting envelope (out[lidx-1] is already widened bottom-up!) so patches never poke outward as halos.
        # In LED Lightbox mode, each sheet is independently perimeter-mounted on frame spacers (NOT stacked onto interior L_{i-1}),
        # and L_{n-2} intentionally has L_{n-1} carved out, so the valid sheet boundary is base_sheet.
        support_env = base_sheet if (lidx == 0 or is_led) else ((out[lidx - 1] | out[lidx]) & base_sheet)
        clip_mask = (~eff_protect) if lidx == 0 else (support_env & (~eff_protect))
        hidden_clip = clip_mask & occ_above

        patch_roi = np.zeros((H, W), dtype=np.uint8)
        k_3x3 = np.ones((3, 3), dtype=np.uint8)
        neck_r = max(2, int(round((1.1 + 0.4 * max(0, int(pass_idx) - 1)) * float(ppm))))
        k_neck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * neck_r + 1, 2 * neck_r + 1))
        final_clip = clip_mask
        # Keep die-cut pass 2+ bridging confined to support_env or occluded corridors (never extruding visible rim tumors!);
        # on full-bleed framed shadowboxes, pass 2+ may widen interior mullion/beam necks across window cutouts inside base_sheet.
        is_framed_sheet = bool(
            base_sheet[0, 0] and base_sheet[0, -1] and base_sheet[-1, 0] and base_sheet[-1, -1]
        )
        for fg in frag_list:
            fg_r = cv2.resize(fg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
            ys_f, xs_f = np.where(fg_r)
            if len(ys_f) == 0:
                continue
            fg_area_mm2 = float(len(ys_f)) / max(float(ppm) * float(ppm), 1e-6)
            # Ring-pinch torn web emitted by audit_svg_peel_integrity (web lies inside existing 1-CC sheet, disjoint from main_r):
            # thicken the torn web cleanly instead of trimming or drawing a detached-island bridge line!
            is_ring_web = bool(
                int((fg_r & (m_u8 > 0)).sum()) >= int(0.5 * max(1, len(ys_f)))
                and not (fg_r & main_r).any()
            )
            if is_ring_web:
                if pass_idx >= 2 and lidx > 0:
                    eff_clip_mask = (base_sheet & (~eff_protect)) if is_framed_sheet else ((support_env | occ_above) & base_sheet & (~eff_protect))
                else:
                    eff_clip_mask = clip_mask
                final_clip = eff_clip_mask
                web_wide = (cv2.dilate(fg_r.astype(np.uint8), k_neck) > 0) & eff_clip_mask
                if web_wide.any():
                    m_u8[web_wide] = 1
                    patch_roi[web_wide] = 1
                continue
            # On interior layers (lidx > 0), tiny pinched rim-tip beads outside eff_protect
            # are trimmed back along their <1.0mm stem ONLY if trimming does not sever a larger lobe (>3.5x bead area).
            spur_area_lim = 1.8 if pass_idx <= 1 else (4.5 if pass_idx == 2 else 9.0)
            if lidx > 0 and fg_area_mm2 < spur_area_lim and not (fg_r & eff_protect).any():
                trim_r = max(2, int(round(1.1 * float(ppm))))
                k_trim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * trim_r + 1, 2 * trim_r + 1))
                fg_dil = cv2.dilate(fg_r.astype(np.uint8), k_trim) > 0
                cand_trim = (m_u8 > 0) & (~(fg_dil & (~main_target)))
                if cand_trim.any():
                    cand_keep = _keep_largest_cc(cand_trim)
                    lost_px = int((m_u8 > 0).sum()) - int(cand_keep.sum())
                    max_loss_px = max(60, int(round(3.5 * fg_area_mm2 * float(ppm) * float(ppm))))
                    if lost_px <= max_loss_px:
                        m_u8 = cand_keep.astype(np.uint8)
                        continue
            # First try thickening the ACTUAL existing thin neck inside m_u8 connecting fg_r to main_r!
            neck_pool = (m_u8 > 0) & (~main_r) & (~fg_r)
            n_nk, cc_nk = cv2.connectedComponents(neck_pool.astype(np.uint8), connectivity=8)
            existing_neck = np.zeros((H, W), dtype=bool)
            for nl in range(1, n_nk):
                nm = cc_nk == nl
                touch = cv2.dilate(nm.astype(np.uint8), k_3x3) > 0
                if (touch & fg_r).any() and (touch & main_r).any():
                    existing_neck |= nm
            if pass_idx >= 2 and lidx > 0:
                if is_framed_sheet:
                    eff_clip_mask = base_sheet & (~eff_protect)
                elif pass_idx >= 3:
                    # On die-cuts at pass 3, allow narrow local widening along the existing neck (never jumping across base_sheet)
                    local_env = (cv2.dilate(m_u8, k_pad) > 0) | support_env | occ_above
                    eff_clip_mask = local_env & base_sheet & (~eff_protect)
                else:
                    eff_clip_mask = (support_env | occ_above) & base_sheet & (~eff_protect)
            else:
                eff_clip_mask = clip_mask
            final_clip = eff_clip_mask
            if existing_neck.any():
                neck_wide = (cv2.dilate(existing_neck.astype(np.uint8), k_neck) > 0) & eff_clip_mask
                if neck_wide.any():
                    m_u8[neck_wide] = 1
                    patch_roi[neck_wide] = 1
                    if pass_idx <= 1:
                        continue
            best_k = int(np.argmin(dist_m[ys_f, xs_f]))
            y1, x1 = int(ys_f[best_k]), int(xs_f[best_k])
            y2, x2 = int(nearest_idx[0, y1, x1]), int(nearest_idx[1, y1, x1])
            line_m = np.zeros((H, W), dtype=np.uint8)
            cv2.line(line_m, (x1, y1), (x2, y2), 1, thickness=thick_px)
            # Reinforce the exact shortest neck; only cushion thin/small protruding tips (never bloat large structural lobes)
            need_fg_pad = fg_area_mm2 <= 40.0
            if not need_fg_pad:
                fg_dist = cv2.distanceTransform(
                    np.pad(fg_r.astype(np.uint8), 1, mode="constant", constant_values=0),
                    cv2.DIST_L2,
                    5,
                )[1:-1, 1:-1]
                need_fg_pad = (2.0 * float(fg_dist.max()) / max(float(ppm), 1e-6)) < 3.0
            if need_fg_pad:
                fg_pad = cv2.dilate(fg_r.astype(np.uint8), k_pad) > 0
                raw_add = (line_m > 0) | fg_pad
            else:
                raw_add = line_m > 0
            new_all = raw_add & (~(m_u8 > 0)) & eff_clip_mask
            new_hid = new_all & hidden_clip
            # Prefer hidden corridor on pass 1 ONLY when >=80% of NEW bridge pixels actually fit underneath upper layers!
            if lidx > 0 and pass_idx <= 1 and new_all.any() and int(new_hid.sum()) >= int(0.80 * int(new_all.sum())):
                added = new_hid
            else:
                added = new_all if new_all.any() else (raw_add & eff_clip_mask)
            m_u8[added] = 1
            patch_roi[added] = 1
        if patch_roi.any():
            # Locally smooth the bridge junction so no secondary concave micro-pinch forms beside the patch
            roi_dil = cv2.dilate(patch_roi, k_close) > 0
            m_closed = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, k_close, borderType=cv2.BORDER_CONSTANT, borderValue=0)
            m_u8[(m_closed > 0) & roi_dil & final_clip] = 1
        if pass_idx >= 3 and lidx > 0:
            r_clean = max(2, int(round(0.56 * float(ppm))))
            k_clean = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_clean + 1, 2 * r_clean + 1))
            opened_p3 = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_clean)
            if opened_p3.any():
                kept_p3 = _keep_largest_cc(opened_p3 > 0) | ((m_u8 > 0) & eff_protect)
                kept_p3 = _keep_largest_cc(kept_p3)
                if int(kept_p3.sum()) >= int(0.85 * int((m_u8 > 0).sum())):
                    m_u8 = kept_p3.astype(np.uint8)
        orig_lidx = out[lidx] > 0
        cand_raw = (m_u8 > 0) & base_sheet if (is_led and lidx > 0) else (m_u8 > 0)
        cand = _keep_largest_cc(cand_raw) if n_orig_cc == 1 else cand_raw
        # Per-hero IoU >= 0.85 rollback guard on structural patch pass
        if cand.any() and hero_boxes_norm:
            for x1, y1, x2, y2 in hero_boxes_norm:
                b_roi = orig_lidx[y1:y2, x1:x2]
                if int(b_roi.sum()) < 25:
                    continue
                a_roi = cand[y1:y2, x1:x2]
                union_px = int((b_roi | a_roi).sum())
                if float((b_roi & a_roi).sum()) / float(max(union_px, 1)) < 0.85:
                    cand_rb = cand.copy()
                    cand_rb[y1:y2, x1:x2] = b_roi | a_roi
                    if n_orig_cc != 1 or int(cv2.connectedComponents(cand_rb.astype(np.uint8), connectivity=8)[0] - 1) == 1:
                        cand = cand_rb
        if not cand.any():
            continue
        if n_orig_cc == 1:
            n_cand_cc = int(cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)[0] - 1)
            if n_cand_cc != 1:
                continue
        # Preserve support_env invariant: any new patch pixels outside out[lidx-1] must propagate downward through
        # out[1..lidx-1] (0 visible impact since occluded by lidx) or fall back strictly to support_env.
        # Perimeter-mounted LED Lightbox sheets are independent of interior L_{lidx-1}, so skip stacked rollback.
        prop_updates: Dict[int, np.ndarray] = {}
        if lidx > 0 and not is_led:
            delta = cand & (~orig_lidx) & (~(out[lidx - 1] > 0))
            if delta.any():
                prop_ok = True
                for k in range(lidx - 1, 0, -1):
                    orig_k = out[k] > 0
                    if not (delta & (~orig_k)).any():
                        break
                    cand_k = (orig_k | delta) & base_sheet
                    n_orig_k = int(cv2.connectedComponentsWithStats(orig_k.astype(np.uint8), connectivity=8)[0] - 1)
                    if n_orig_k == 1:
                        n_cand_k = int(cv2.connectedComponentsWithStats(cand_k.astype(np.uint8), connectivity=8)[0] - 1)
                        if n_cand_k != 1:
                            prop_ok = False
                            break
                    prop_updates[k] = cand_k
                if prop_ok:
                    for k, cand_k in prop_updates.items():
                        prev_m = (prop_updates.get(k - 1, out[k - 1]) > 0)
                        next_m = cand if (k + 1 == lidx) else (prop_updates.get(k + 1, out[k + 1]) > 0)
                        if not np.any(cand_k ^ prev_m) or not np.any(cand_k ^ next_m):
                            prop_ok = False
                            break
                if not prop_ok:
                    prop_updates.clear()
                    cand = cand & support_env
                    if n_orig_cc == 1 and cand.any():
                        cand = _keep_largest_cc(cand)
        # Guard against collapsing layer into a bit-identical duplicate of adjacent cut layers
        prev_cmp = (prop_updates.get(lidx - 1, out[lidx - 1]) > 0) if lidx > 0 else None
        if lidx > 0 and not np.any(cand ^ prev_cmp):
            continue
        if lidx + 1 < len(out) and not np.any(cand ^ (out[lidx + 1] > 0)):
            continue
        for k, cand_k in prop_updates.items():
            out[k] = cand_k
        out[lidx] = cand
    return out


def _border_coverage(mask: np.ndarray) -> Tuple[float, float, float, float]:
    """Return True-pixel fraction along (top, bottom, left, right) outer canvas edges."""
    return (
        float(mask[0, :].mean()),
        float(mask[-1, :].mean()),
        float(mask[:, 0].mean()),
        float(mask[:, -1].mean()),
    )


def _bridge_targets_from_orig(
    orig: np.ndarray,
    merged: np.ndarray,
    clip_env: np.ndarray,
    cc_m: np.ndarray,
    anchor_lbl: int,
    targets: set,
) -> np.ndarray:
    """Restore minimal lost original bridge components in orig & clip_env connecting target CCs back to anchor_lbl."""
    lost = orig & clip_env & (~merged)
    if len(targets) < 2 or not lost.any():
        return merged
    H, W = orig.shape
    n_lost, cc_l = cv2.connectedComponents(lost.astype(np.uint8), connectivity=8)
    if n_lost <= 1:
        return merged

    lost_to_cand: Dict[int, set] = {}
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            ys0 = slice(max(0, -dy), H - max(0, dy))
            xs0 = slice(max(0, -dx), W - max(0, dx))
            ys1 = slice(max(0, dy), H - max(0, -dy))
            xs1 = slice(max(0, dx), W - max(0, -dx))
            a = cc_l[ys0, xs0]
            b = cc_m[ys1, xs1]
            hit = (a > 0) & (b > 0)
            if hit.any():
                pairs = np.unique((a[hit].astype(np.int64) << 32) | b[hit].astype(np.int64))
                for code in pairs.tolist():
                    l_id = int(code >> 32)
                    c_id = int(code & 0xFFFFFFFF)
                    lost_to_cand.setdefault(l_id, set()).add(c_id)

    cand_to_lost: Dict[int, List[int]] = {}
    for l_id, c_set in lost_to_cand.items():
        if len(c_set) >= 2:
            for c_id in c_set:
                cand_to_lost.setdefault(c_id, []).append(l_id)

    parent_cand: Dict[int, Optional[Tuple[int, int]]] = {anchor_lbl: None}
    queue: List[int] = [anchor_lbl]
    q_idx = 0
    while q_idx < len(queue):
        cur_c = queue[q_idx]
        q_idx += 1
        for l_id in cand_to_lost.get(cur_c, ()):
            for nxt_c in lost_to_cand[l_id]:
                if nxt_c not in parent_cand:
                    parent_cand[nxt_c] = (cur_c, l_id)
                    queue.append(nxt_c)

    bridge_lids = set()
    for t_lbl in targets:
        if t_lbl == anchor_lbl or t_lbl not in parent_cand:
            continue
        cur = t_lbl
        while parent_cand.get(cur) is not None:
            prev_c, l_id = parent_cand[cur]  # type: ignore[misc]
            bridge_lids.add(l_id)
            cur = prev_c
    if bridge_lids:
        return merged | np.isin(cc_l, list(bridge_lids))
    return merged


def _build_pen_keep_masks(
    pen_draw_paths: Optional[List[Dict[str, Any]]],
    orig_masks: List[np.ndarray],
    ppm: float,
) -> Dict[int, np.ndarray]:
    """Build >=1.6 mm pen-stroke keepout masks clamped inside pre-open host masks and propagated downward."""
    if not pen_draw_paths or not orig_masks:
        return {}
    n_layers = len(orig_masks)
    H, W = orig_masks[0].shape
    raw_by_layer: Dict[int, np.ndarray] = {}
    for p_item in pen_draw_paths:
        hi_p = int(p_item.get("host_layer_idx", -1))
        if not (0 <= hi_p < n_layers):
            continue
        polys_px = p_item.get("polylines_px")
        polys_mm = p_item.get("polylines_mm")
        if polys_px is None and polys_mm is None:
            continue
        pm = raw_by_layer.get(hi_p)
        if pm is None:
            pm = np.zeros((H, W), dtype=np.uint8)
            raw_by_layer[hi_p] = pm
        if polys_px is not None:
            polys_iter = polys_px
            scale = 1.0
        else:
            polys_iter = polys_mm or []
            scale = float(ppm)
        for poly in polys_iter:
            if not poly:
                continue
            pts = np.rint(np.asarray(poly, dtype=np.float64) * scale).astype(np.int32)
            if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) == 0:
                continue
            if len(pts) == 1:
                cx, cy = int(pts[0, 0]), int(pts[0, 1])
                if 0 <= cx < W and 0 <= cy < H:
                    cv2.circle(pm, (cx, cy), 1, 1, thickness=-1)
            else:
                cv2.polylines(pm, [pts.reshape(-1, 1, 2)], False, 1, thickness=2)
    if not raw_by_layer:
        return {}

    r_pk = max(3, int(round(1.6 * float(ppm))))
    k_pk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_pk + 1, 2 * r_pk + 1))
    keep_by_layer: Dict[int, np.ndarray] = {}
    for hi_p, pm in raw_by_layer.items():
        if not pm.any():
            continue
        dil = cv2.dilate(pm, k_pk) > 0
        clamped = dil & (orig_masks[hi_p] > 0)
        if clamped.any():
            keep_by_layer[hi_p] = clamped
    # Propagate monotonically downward (0..hi_p) so supporting layers never undercut pen-hosting arms
    for hi_p in sorted(list(keep_by_layer.keys()), reverse=True):
        src = keep_by_layer[hi_p]
        for j in range(hi_p - 1, -1, -1):
            sub = src & (orig_masks[j] > 0)
            if sub.any():
                keep_by_layer[j] = (keep_by_layer[j] | sub) if j in keep_by_layer else sub
    return keep_by_layer


def _restore_rim_and_bridges(
    orig: np.ndarray,
    cand: np.ndarray,
    clip_env: np.ndarray,
    ppm: float,
    n_orig_cc: int,
    required_keep: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Preserve a full-bleed 4-sided outer perimeter rim and re-anchor severed interior/pen lobes via original bridges."""
    H, W = orig.shape
    rim_px = min(max(3, int(round(6.0 * float(ppm)))), max(3, min(H, W) // 4))
    border_band = np.zeros((H, W), dtype=bool)
    border_band[:rim_px, :] = True
    border_band[H - rim_px:, :] = True
    border_band[:, :rim_px] = True
    border_band[:, W - rim_px:] = True

    orig_rim = orig & clip_env & border_band
    _, cc_r = cv2.connectedComponents(orig_rim.astype(np.uint8), connectivity=8)
    edge_lbls = set(np.unique(np.concatenate([cc_r[0, :], cc_r[-1, :], cc_r[:, 0], cc_r[:, -1]]))) - {0}
    if not edge_lbls:
        return cand
    rim_keep = np.isin(cc_r, list(edge_lbls))
    merged = (cand | rim_keep) & clip_env

    n_cc, cc_m, st_m, _ = cv2.connectedComponentsWithStats(merged.astype(np.uint8), connectivity=8)
    rim_cc_lbls = set(np.unique(cc_m[rim_keep])) - {0}
    if not rim_cc_lbls:
        return merged

    if n_cc > 2:
        min_lobe_px = max(12, int(round(3.0 * float(ppm) * float(ppm))))
        targets = set(rim_cc_lbls)
        for lbl in range(1, n_cc):
            if lbl not in targets and int(st_m[lbl, cv2.CC_STAT_AREA]) >= min_lobe_px:
                targets.add(lbl)
        if required_keep is not None and required_keep.any():
            targets |= (set(np.unique(cc_m[required_keep])) - {0})
        anchor_lbl = max(rim_cc_lbls, key=lambda lb: int(st_m[lb, cv2.CC_STAT_AREA]))
        merged = _bridge_targets_from_orig(orig, merged, clip_env, cc_m, anchor_lbl, targets)

    if n_orig_cc == 1:
        _, cc_f, st_f, _ = cv2.connectedComponentsWithStats(merged.astype(np.uint8), connectivity=8)
        f_rim_lbls = set(np.unique(cc_f[rim_keep])) - {0}
        if f_rim_lbls:
            best_rim = max(f_rim_lbls, key=lambda lb: int(st_f[lb, cv2.CC_STAT_AREA]))
            return cc_f == best_rim
        return _keep_largest_cc(merged)
    return merged


def smooth_for_cut_budget(
    masks: List[np.ndarray],
    ppm: float,
    pass_idx: int = 1,
    protect_top_layers: int = 0,
    protect_bboxes_px: Optional[List[Tuple[int, int, int, int]]] = None,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    multipiece_layer_indices: Optional[List[int]] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
) -> List[np.ndarray]:
    """Gently smooth micro-notches and fill tiny interior pinholes to reduce blade lifts and cut time."""
    if len(masks) < 2:
        return [m.copy() for m in masks]

    out = [m.copy() for m in masks]
    H, W = out[0].shape
    base_sheet = out[0] > 0
    protect_zone = np.zeros((H, W), dtype=bool)
    for bx1, by1, bx2, by2 in (protect_bboxes_px or []):
        x1, y1 = max(0, int(bx1) - 2), max(0, int(by1) - 2)
        x2, y2 = min(W, int(bx2) + 2), min(H, int(by2) + 2)
        if x2 > x1 and y2 > y1:
            protect_zone[y1:y2, x1:x2] = True

    pen_keep_masks = _build_pen_keep_masks(pen_draw_paths, out, float(ppm))

    end_idx = max(1, len(out) - max(0, int(protect_top_layers)))
    min_hole_mm2 = 7.5 if pass_idx <= 1 else 16.0
    min_hole_px = min_hole_mm2 * (float(ppm) ** 2)
    r_px = max(1, int(round((0.40 if pass_idx <= 1 else 0.70) * float(ppm))))
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_px + 1, 2 * r_px + 1))

    mp_set = {int(idx) for idx in (multipiece_layer_indices or ()) if 0 <= int(idx) < len(out)}
    for i in range(1, end_idx):
        if i in mp_set:
            continue
        orig = out[i] > 0
        if not orig.any():
            continue
        has_full_rim = min(_border_coverage(orig)) >= 0.95
        n_orig_cc = int(cv2.connectedComponentsWithStats(orig.astype(np.uint8), connectivity=8)[0] - 1)
        m_u8 = orig.astype(np.uint8)
        closed = cv2.morphologyEx(m_u8, cv2.MORPH_CLOSE, ker)
        opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, ker) > 0
        if not opened.any():
            continue

        # Fill small non-protected interior holes that drive excessive blade lifts
        inv = (~opened).astype(np.uint8)
        n_h, cc_h, st_h, _ = cv2.connectedComponentsWithStats(inv, connectivity=8)
        cand = opened.copy()
        for lbl in range(1, n_h):
            area = int(st_h[lbl, cv2.CC_STAT_AREA])
            if area >= min_hole_px:
                continue
            x0 = int(st_h[lbl, cv2.CC_STAT_LEFT])
            y0 = int(st_h[lbl, cv2.CC_STAT_TOP])
            w0 = int(st_h[lbl, cv2.CC_STAT_WIDTH])
            h0 = int(st_h[lbl, cv2.CC_STAT_HEIGHT])
            if x0 == 0 or y0 == 0 or (x0 + w0) >= W or (y0 + h0) >= H:
                continue
            cand[cc_h == lbl] = True

        # Preserve protected text zones, true apertures, and pen-hosting keepout halos verbatim inside (out[i-1] | orig) & base_sheet
        ap_open_s = _ap_open_mask_for_layer((H, W), i, orig, true_aperture_bboxes_px)
        eff_prot_s = (protect_zone | ap_open_s) if ap_open_s is not None else protect_zone
        if eff_prot_s.any():
            cand = np.where(eff_prot_s, orig, cand)
        pen_keep_i = pen_keep_masks.get(i)
        if pen_keep_i is not None:
            cand = cand | pen_keep_i
        support_env = (out[i - 1] > 0) | orig
        clip_env = support_env & base_sheet
        cand = cand & clip_env
        if has_full_rim:
            cand = _restore_rim_and_bridges(orig, cand, clip_env, float(ppm), n_orig_cc, required_keep=pen_keep_i)
        else:
            if pen_keep_i is not None and pen_keep_i.any() and cand.any():
                n_cc, cc_m, st_m, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
                if n_cc > 2:
                    anchor_lbl = max(range(1, n_cc), key=lambda lb: int(st_m[lb, cv2.CC_STAT_AREA]))
                    req_lbls = set(np.unique(cc_m[pen_keep_i])) - {0}
                    cand = _bridge_targets_from_orig(orig, cand, clip_env, cc_m, anchor_lbl, {anchor_lbl} | req_lbls)
            if n_orig_cc == 1 and cand.any():
                cand = _keep_largest_cc(cand)
        if not cand.any():
            continue
        # Never collapse a layer into a bit-identical copy of an adjacent layer
        if not np.any(cand ^ (out[i - 1] > 0)):
            continue
        if i + 1 < len(out) and not np.any(cand ^ (out[i + 1] > 0)):
            continue
        out[i] = cand
    return out


def advise_stack(
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    ppm: float,
    multipiece_layer_indices: Optional[List[int]] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    style_profile: str = "classic",
) -> Dict[str, Any]:
    """Fast deterministic (<100 ms) millimeter peel-integrity, island, pinch, and occlusion advisor."""
    eff_style = str(style_profile or "classic").strip().lower()
    if eff_style not in VALID_STYLE_PROFILES:
        eff_style = "classic"
    norm_fin = normalize_palette_finishes(palette_finishes) if palette_finishes else None
    if not masks:
        return {
            "layer_count": 0,
            "layers": [],
            "total_pinches": 0,
            "floating_island_layers": [],
            "occluded_layers": [],
            "recommendations": [],
            "peel_ok": True,
        }
    p = max(float(ppm), 1e-3)
    p2 = p * p
    H, W = masks[0].shape[:2]
    mp_set = {int(idx) for idx in (multipiece_layer_indices or ()) if 0 <= int(idx) < len(masks)}
    r_matte_base = 0.575 if eff_style == "contour_relief" else 0.70
    r_neck = max(1, int(round(r_matte_base * p)))
    k_neck = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_neck + 1, 2 * r_neck + 1))
    r_neck_glitter = max(1, int(round(0.50 * float(GLITTER_MIN_PEEL_NECK_MM) * p)))
    k_neck_glitter = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_neck_glitter + 1, 2 * r_neck_glitter + 1))
    k_3x3 = np.ones((3, 3), dtype=np.uint8)

    # Precompute cumulative occlusion from top down in O(N)
    occ_above_list: List[np.ndarray] = [np.zeros((H, W), dtype=bool)] * len(masks)
    running_occ = np.zeros((H, W), dtype=bool)
    for i in range(len(masks) - 1, -1, -1):
        occ_above_list[i] = running_occ.copy()
        running_occ = running_occ | (masks[i] > 0)

    layer_reports: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []
    floating_island_layers: List[int] = []
    occluded_layers: List[int] = []
    total_pinches = 0

    for i, raw_m in enumerate(masks):
        m_bool = raw_m > 0
        m_u8 = m_bool.astype(np.uint8)
        area_px = int(m_u8.sum())
        area_mm2 = round(float(area_px) / p2, 2)
        occ_above = occ_above_list[i]
        vis_px = int((m_bool & (~occ_above)).sum())
        vis_mm2 = round(float(vis_px) / p2, 2)
        occ_frac = round(1.0 - (float(vis_px) / max(float(area_px), 1.0)), 4) if area_px > 0 else 1.0

        n_cc, _, stats, centroids = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
        islands: List[Dict[str, Any]] = []
        for lbl in range(1, n_cc):
            a_mm2 = round(float(stats[lbl, cv2.CC_STAT_AREA]) / p2, 2)
            islands.append({
                "area_mm2": a_mm2,
                "cx_mm": round(float(centroids[lbl, 0]) / p, 2),
                "cy_mm": round(float(centroids[lbl, 1]) / p, 2),
            })
        islands.sort(key=lambda x: -x["area_mm2"])
        island_count = len(islands)

        layer_hex = colors[i] if i < len(colors) else "#000000"
        try:
            norm_layer_hex = normalize_hex_color(str(layer_hex))
        except ValueError:
            norm_layer_hex = str(layer_hex).upper()
        layer_finish = norm_fin.get(norm_layer_hex, "matte") if norm_fin else "matte"
        matte_req_mm = float(CONTOUR_MATTE_MIN_PEEL_NECK_MM) if eff_style == "contour_relief" else 1.4
        req_neck_mm = max(matte_req_mm, float(GLITTER_MIN_PEEL_NECK_MM)) if layer_finish == "glitter" else matte_req_mm

        # Detect < req_neck_mm structural pinches via morphological opening + EDT
        pinches: List[Dict[str, Any]] = []
        min_neck_mm = 0.0
        if area_px > 0:
            dt_px = cv2.distanceTransform(m_u8, cv2.DIST_L2, 5)
            k_probe_l = k_neck_glitter if layer_finish == "glitter" else k_neck
            opened = cv2.morphologyEx(m_u8, cv2.MORPH_OPEN, k_probe_l) > 0
            n_open, cc_open, st_open, _ = cv2.connectedComponentsWithStats(opened.astype(np.uint8), connectivity=8)
            valid_open_lbls = {
                lb for lb in range(1, n_open) if float(st_open[lb, cv2.CC_STAT_AREA]) / p2 >= 1.5
            }
            if len(valid_open_lbls) > island_count:
                pinch_zone = m_bool & (~opened)
                n_pz, cc_pz, st_pz, cen_pz = cv2.connectedComponentsWithStats(pinch_zone.astype(np.uint8), connectivity=8)
                for plb in range(1, n_pz):
                    pmask = cc_pz == plb
                    touch = cv2.dilate(pmask.astype(np.uint8), k_3x3) > 0
                    touched_open = (set(np.unique(cc_open[touch])) & valid_open_lbls)
                    if len(touched_open) >= 2:
                        neck_mm = round(float(2.0 * dt_px[pmask].max() / p), 2)
                        if neck_mm < req_neck_mm:
                            pinches.append({
                                "x_mm": round(float(cen_pz[plb, 0]) / p, 2),
                                "y_mm": round(float(cen_pz[plb, 1]) / p, 2),
                                "neck_mm": neck_mm,
                            })
            if pinches:
                min_neck_mm = min(pt["neck_mm"] for pt in pinches)
            else:
                min_neck_mm = round(float(2.0 * dt_px.max() / p), 2)

        total_pinches += len(pinches)
        is_mp = i in mp_set
        if island_count > 1 and not is_mp:
            floating_island_layers.append(i)
            recommendations.append({
                "layer_idx": i,
                "issue": "floating_islands",
                "severity": "high",
                "x_mm": islands[1]["cx_mm"],
                "y_mm": islands[1]["cy_mm"],
                "action": "promote_to_flat_glue_applique" if islands[1]["area_mm2"] >= 6.0 else "prune_or_bridge",
                "detail": f"L{i:02d} has {island_count} islands (secondary area {islands[1]['area_mm2']:.1f} mm2).",
            })
        if i > 0 and occ_frac >= 0.96 and area_px > 0:
            occluded_layers.append(i)
            recommendations.append({
                "layer_idx": i,
                "issue": "heavily_occluded",
                "severity": "medium",
                "x_mm": islands[0]["cx_mm"] if islands else 0.0,
                "y_mm": islands[0]["cy_mm"] if islands else 0.0,
                "action": "adjust_layer_count_or_punch_window",
                "detail": f"L{i:02d} is {occ_frac * 100:.1f}% occluded by upper layers (visible {vis_mm2:.1f} mm2).",
            })
        for pt in pinches:
            recommendations.append({
                "layer_idx": i,
                "issue": "thin_neck_pinch",
                "severity": "high",
                "x_mm": pt["x_mm"],
                "y_mm": pt["y_mm"],
                "action": "widen_neck_or_move_detail_to_joy_pen",
                "detail": f"L{i:02d} has {pt['neck_mm']:.2f} mm neck (< {req_neck_mm:.2f} mm) at ({pt['x_mm']:.1f}, {pt['y_mm']:.1f}) mm.",
            })

        layer_reports.append({
            "layer_idx": i,
            "color": colors[i] if i < len(colors) else "#000000",
            "finish": layer_finish,
            "bonding": bondings[i] if i < len(bondings) else "FOAM_TAPE",
            "is_multipiece": is_mp,
            "island_count": island_count,
            "islands": islands[:8],
            "area_mm2": area_mm2,
            "visible_area_mm2": vis_mm2,
            "occluded_fraction": occ_frac,
            "min_neck_mm": min_neck_mm,
            "pinches": pinches,
        })

    return {
        "layer_count": len(masks),
        "layers": layer_reports,
        "total_pinches": total_pinches,
        "floating_island_layers": floating_island_layers,
        "occluded_layers": occluded_layers,
        "recommendations": recommendations,
        "peel_ok": (total_pinches == 0 and len(floating_island_layers) == 0),
    }
