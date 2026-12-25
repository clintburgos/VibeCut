"""Compute quantization detail-sacrifice maps and carve flow-aligned, cut-budget-throttled, peel-safe decorative cut-infill into dead cardstock slabs."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from contracts import estimate_cut_time_min_raw
from .semantic_detail_triage import (
    _color_to_lab,
    _detect_bilateral_eye_face_mask,
    _disk_kernel,
    _is_peel_safe_single_cc,
    _padded_edt,
    _parse_rgb_tuple,
    _rasterize_pen_paths,
    _rgb_to_lab,
)


def composite_stack_rgb(masks_b2f: Sequence[np.ndarray], colors_b2f: Sequence[Any]) -> np.ndarray:
    """Composite back-to-front boolean layer masks and colors into a flat uint8 RGB image."""
    if not masks_b2f:
        return np.zeros((1, 1, 3), dtype=np.uint8)
    H, W = masks_b2f[0].shape
    out = np.zeros((H, W, 3), dtype=np.uint8)
    for mask, col in zip(masks_b2f, colors_b2f):
        m = np.asarray(mask, dtype=bool)
        if m.any():
            out[m] = np.array(_parse_rgb_tuple(col), dtype=np.uint8)
    return out


def compute_detail_sacrifice_map(
    source_rgb: np.ndarray,
    quantized_rgb: np.ndarray,
    ppm: float,
    sigma_mm: float = 2.5,
) -> np.ndarray:
    """Compute perceptual Detail-Sacrifice field S_sac in [0, 1] from local CIELAB std loss."""
    H, W = quantized_rgb.shape[:2]
    src = (
        source_rgb
        if source_rgb.shape[:2] == (H, W)
        else cv2.resize(source_rgb, (W, H), interpolation=cv2.INTER_AREA)
    )
    sig_px = max(1.0, float(sigma_mm) * max(float(ppm), 1e-3))

    def _local_lab_std(rgb_im: np.ndarray) -> np.ndarray:
        lab = _rgb_to_lab(rgb_im)
        var_sum = np.zeros((H, W), dtype=np.float32)
        for ch in range(3):
            c = lab[..., ch]
            mu = cv2.GaussianBlur(c, (0, 0), sigmaX=sig_px)
            mu2 = cv2.GaussianBlur(c * c, (0, 0), sigmaX=sig_px)
            var_sum += np.maximum(0.0, mu2 - mu * mu)
        return np.sqrt(var_sum)

    sig_src = _local_lab_std(src)
    sig_quant = _local_lab_std(quantized_rgb)
    loss = np.maximum(0.0, sig_src - sig_quant)
    return np.clip((loss - 3.5) / 10.5, 0.0, 1.0).astype(np.float32)


def _estimate_stack_cut_metrics(masks_b2f: Sequence[np.ndarray], ppm: float) -> Tuple[float, int]:
    """Estimate total cut path length (meters) and blade lift count across all layer masks."""
    ppm_f = max(float(ppm), 1e-3)
    total_mm = 0.0
    total_lifts = 0
    for mask in masks_b2f:
        u8 = np.asarray(mask, dtype=np.uint8)
        if not u8.any():
            continue
        cnts, _ = cv2.findContours(np.pad(u8, 1, mode="constant", constant_values=0), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            if len(cnt) < 3:
                continue
            total_mm += float(cv2.arcLength(cnt, True)) / ppm_f
            total_lifts += 1
    return total_mm / 1000.0, total_lifts


def _compute_structure_tensor_flow(L_img: np.ndarray, ppm: float) -> Tuple[np.ndarray, np.ndarray]:
    """Compute local structure-tensor coherence kappa in [0, 1] and tangent flow angle theta_flow (degrees)."""
    gx = cv2.Sobel(L_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L_img, cv2.CV_32F, 0, 1, ksize=3)
    sig_j = max(1.5, 3.0 * max(float(ppm), 1e-3))
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), sigmaX=sig_j)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), sigmaX=sig_j)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), sigmaX=sig_j)
    tr = jxx + jyy
    disc = np.sqrt(np.maximum(0.0, (jxx - jyy) ** 2 + 4.0 * jxy * jxy))
    kappa = np.clip(disc / (tr + 1e-5), 0.0, 1.0).astype(np.float32)
    theta_grad = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    theta_flow_deg = (np.degrees(theta_grad + 0.5 * math.pi) % 180.0).astype(np.float32)
    return kappa, theta_flow_deg


def _stamp_zero_hairpin_motif(
    shape_hw: Tuple[int, int],
    cx: float,
    cy: float,
    angle_deg: float,
    rx_px: float,
    ry_px: float,
    motif_kind: str,
) -> Tuple[np.ndarray, float]:
    """Stamp a smooth, zero-hairpin craft cutout primitive and return (bool_mask, approx_perim_px)."""
    H, W = shape_hw
    canvas = np.zeros((H, W), dtype=np.uint8)
    a_rad = math.radians(float(angle_deg))
    ca, sa = math.cos(a_rad), math.sin(a_rad)

    if motif_kind == "deco_diamond":
        # Maintain ry / rx >= 0.60 so every interior angle >= 61.9 deg (strictly zero <30 deg hairpins)
        rx = max(4.0, float(rx_px))
        ry = max(3.0, float(ry_px), 0.60 * rx)
        loc = np.array([[rx, 0.0], [0.0, ry], [-rx, 0.0], [0.0, -ry]], dtype=np.float32)
        rot = np.column_stack([loc[:, 0] * ca - loc[:, 1] * sa + cx, loc[:, 0] * sa + loc[:, 1] * ca + cy])
        cv2.fillConvexPoly(canvas, np.rint(rot).astype(np.int32), 1)
        perim = 4.0 * math.hypot(rx, ry)

    elif motif_kind == "rounded_pill":
        rad = max(2, int(math.ceil(ry_px)))
        half_l = max(1.0, float(rx_px) - float(rad))
        p1 = (int(round(cx - half_l * ca)), int(round(cy - half_l * sa)))
        p2 = (int(round(cx + half_l * ca)), int(round(cy + half_l * sa)))
        cv2.line(canvas, p1, p2, 1, thickness=2 * rad)
        cv2.circle(canvas, p1, rad, 1, -1)
        cv2.circle(canvas, p2, rad, 1, -1)
        perim = 2.0 * math.pi * rad + 4.0 * half_l

    elif motif_kind == "crescent_scallop":
        # Smooth arched capsule wave with semicircular endcaps (curvature radius >= ry_px -> 0 hairpins)
        rad = max(2, int(math.ceil(ry_px)))
        span = max(float(rad) + 1.0, float(rx_px))
        arch = 0.34 * span
        ts = np.linspace(-1.0, 1.0, 13, dtype=np.float32)
        lx = span * ts
        ly = arch * (1.0 - ts * ts) - 0.5 * arch
        pts = np.column_stack([lx * ca - ly * sa + cx, lx * sa + ly * ca + cy])
        ip = np.rint(pts).astype(np.int32)
        cv2.polylines(canvas, [ip], False, 1, thickness=2 * rad)
        cv2.circle(canvas, (int(ip[0, 0]), int(ip[0, 1])), rad, 1, -1)
        cv2.circle(canvas, (int(ip[-1, 0]), int(ip[-1, 1])), rad, 1, -1)
        perim = 2.0 * math.pi * rad + 2.3 * (2.0 * span)

    elif motif_kind == "mandala_medallion":
        # Smooth overlapping circular quatrefoil pearl (all boundary arcs >= 1.0 mm radius -> 0 hairpins)
        r_c = max(3, int(round(0.80 * ry_px)))
        d_t = max(2, int(round(0.55 * rx_px)))
        r_t = max(3, int(round(0.72 * ry_px)))
        cv2.circle(canvas, (int(round(cx)), int(round(cy))), r_c, 1, -1)
        for delta in (0.0, 180.0):
            ra = math.radians(angle_deg + delta)
            cv2.circle(canvas, (int(round(cx + d_t * math.cos(ra))), int(round(cy + d_t * math.sin(ra)))), r_t, 1, -1)
        perim = 2.0 * math.pi * (r_c + 0.8 * r_t)

    else:
        # Default "almond_leaf": smooth botanical leaf with generous tip curvature radius (>=0.48mm -> 0 hairpins)
        ry = max(3.0, float(ry_px))
        rx = max(ry + 1.0, min(float(rx_px), 2.15 * ry))
        ts = np.linspace(0.0, 2.0 * math.pi, 36, endpoint=False, dtype=np.float32)
        lx = rx * np.cos(ts)
        ly = ry * np.sin(ts) * (0.82 + 0.18 * (np.sin(ts) ** 2))
        px = lx * ca - ly * sa + cx
        py = lx * sa + ly * ca + cy
        cv2.fillPoly(canvas, [np.rint(np.column_stack([px, py])).astype(np.int32)], 1)
        perim = math.pi * (3.0 * (rx + ry) - math.sqrt(max(1.0, (3.0 * rx + ry) * (rx + 3.0 * ry))))

    return canvas > 0, float(perim)


def _select_slab_motif(
    filigree_style: str,
    kappa_vals: np.ndarray,
    theta_vals_deg: np.ndarray,
    mean_l: Optional[float] = None,
    mean_c: Optional[float] = None,
    swatch_lab: Optional[np.ndarray] = None,
) -> str:
    """Choose a zero-hairpin craft motif from explicit style, source LAB material regime, and Structure Tensor stats."""
    st = str(filigree_style or "auto").strip().lower()
    if st == "botanical":
        return "almond_leaf"
    if st == "mandala":
        return "mandala_medallion"
    if st == "art_deco":
        return "deco_diamond"

    # Auto mode: dark low-chroma geologic / alpine rock slabs must never receive stamped dots or floating scratches
    sw_l = float(swatch_lab[0]) if swatch_lab is not None else 50.0
    sw_c = float(math.hypot(float(swatch_lab[1]), float(swatch_lab[2]))) if swatch_lab is not None else 20.0
    if (
        (mean_l is not None and mean_c is not None and mean_l < 44.0 and mean_c < 13.0)
        or (sw_l < 40.0 and sw_c < 10.0 and (mean_c is None or mean_c < 14.5))
    ):
        return "none"

    k_mean = float(kappa_vals.mean()) if kappa_vals.size > 0 else 0.0
    if k_mean < 0.32:
        return "almond_leaf"

    # Measure orthogonal alignment (within +-15 deg of 0 or 90 deg) and angular spread
    mod90 = theta_vals_deg % 90.0
    dist_ortho = np.minimum(mod90, 90.0 - mod90)
    ortho_frac = float((dist_ortho <= 15.0).mean()) if dist_ortho.size > 0 else 0.0
    if k_mean >= 0.45 and ortho_frac >= 0.65:
        return "deco_diamond"

    # Curved undulating flow -> crescent scallop; steady directional strata -> rounded pill
    ang_2 = np.radians(2.0 * theta_vals_deg)
    r_circ = float(math.hypot(float(np.cos(ang_2).mean()), float(np.sin(ang_2).mean()))) if ang_2.size > 0 else 1.0
    return "crescent_scallop" if r_circ < 0.65 else "rounded_pill"


def _rasterize_keepout_regions(
    shape_hw: Tuple[int, int],
    ppm: float,
    text_boxes: Optional[Iterable[Any]],
    pen_draw_paths: Optional[Iterable[Any]],
    water_mask: Optional[np.ndarray],
    aperture_mask: Optional[np.ndarray],
    face_eye_mask: Optional[np.ndarray],
    keepout_masks: Optional[Iterable[np.ndarray]],
    lab_src: np.ndarray,
    auto_detect_faces: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build combined semantic keepout mask and direct eye-core mask."""
    H, W = shape_hw
    keepout = np.zeros((H, W), dtype=bool)
    face_union = np.zeros((H, W), dtype=bool)
    eye_cores = np.zeros((H, W), dtype=bool)

    if face_eye_mask is not None and face_eye_mask.shape == (H, W):
        fm = np.asarray(face_eye_mask, dtype=bool)
        face_union |= fm
        eye_cores |= fm
    if auto_detect_faces:
        fh, ed = _detect_bilateral_eye_face_mask(lab_src, ppm, cy_shift=0.30, rx_scale=1.35, ry_scale=1.50)
        face_union |= fh
        eye_cores |= ed
    if face_union.any():
        keepout |= cv2.dilate(face_union.astype(np.uint8), _disk_kernel(6.0 * ppm)) > 0

    if text_boxes:
        t_raw = np.zeros((H, W), dtype=bool)
        for tb in text_boxes:
            box = tb.get("bbox_px") if isinstance(tb, dict) else tb
            if box and len(box) >= 4:
                x1, y1, x2, y2 = [int(round(v)) for v in box[:4]]
                t_raw[max(0, y1) : min(H, y2), max(0, x1) : min(W, x2)] = True
        if t_raw.any():
            keepout |= cv2.dilate(t_raw.astype(np.uint8), _disk_kernel(5.0 * ppm)) > 0

    if pen_draw_paths:
        p_raw = _rasterize_pen_paths((H, W), pen_draw_paths, ppm)
        if p_raw.any():
            keepout |= cv2.dilate(p_raw.astype(np.uint8), _disk_kernel(3.0 * ppm)) > 0

    if water_mask is not None and water_mask.shape == (H, W) and np.any(water_mask):
        keepout |= cv2.dilate(np.asarray(water_mask, dtype=np.uint8), _disk_kernel(2.0 * ppm)) > 0

    if aperture_mask is not None and aperture_mask.shape == (H, W) and np.any(aperture_mask):
        keepout |= cv2.dilate(np.asarray(aperture_mask, dtype=np.uint8), _disk_kernel(2.0 * ppm)) > 0

    if keepout_masks:
        for km in keepout_masks:
            if km is not None and km.shape == (H, W) and np.any(km):
                keepout |= cv2.dilate(np.asarray(km, dtype=np.uint8), _disk_kernel(2.4 * ppm)) > 0

    return keepout, eye_cores


def carve_sacrifice_ornate_infill(
    masks_b2f: Sequence[np.ndarray],
    colors_b2f: Sequence[Any],
    source_rgb: np.ndarray,
    ppm: float,
    keepout_masks: Optional[Iterable[np.ndarray]] = None,
    text_boxes: Optional[Iterable[Any]] = None,
    pen_draw_paths: Optional[Iterable[Any]] = None,
    water_mask: Optional[np.ndarray] = None,
    aperture_mask: Optional[np.ndarray] = None,
    face_eye_mask: Optional[np.ndarray] = None,
    filigree_style: str = "auto",
    require_sacrifice: bool = True,
    auto_detect_faces: bool = True,
    min_slab_area_frac: float = 0.04,
    min_slab_area_mm2: float = 450.0,
    min_slab_diam_mm: float = 16.0,
    min_sacrifice_mean: float = 0.38,
    min_web_mm: float = 1.85,
    foam_keepout_mm: float = 2.4,
    max_cut_time_min: float = 23.5,
    max_cutouts: int = 90,
    max_carved_frac: float = 0.25,
    pre_cut_time_min: Optional[float] = None,
) -> Tuple[List[np.ndarray], Dict[str, Any]]:
    """Carve flow-aligned, cut-budget-throttled, peel-safe ornate cutouts into texture-sacrificed flat slabs."""
    out_masks = [np.asarray(m, dtype=bool).copy() for m in masks_b2f]
    n_layers = len(out_masks)
    if n_layers < 2:
        return out_masks, {
            "carved_count": 0,
            "slabs_evaluated": 0,
            "slabs_carved": 0,
            "est_cut_time_before_min": 0.0,
            "est_cut_time_after_min": 0.0,
            "motif_counts": {},
            "s_sac": np.zeros((1, 1), dtype=np.float32),
            "keepout_mask": np.zeros((1, 1), dtype=bool),
            "per_layer_stats": [],
        }

    H, W = out_masks[0].shape
    ppm_f = max(float(ppm), 1e-3)
    ppm2 = ppm_f * ppm_f
    canvas_area_mm2 = float(H * W) / ppm2
    min_slab_mm2 = max(float(min_slab_area_mm2), float(min_slab_area_frac) * canvas_area_mm2)

    src_aligned = (
        source_rgb
        if source_rgb.shape[:2] == (H, W)
        else cv2.resize(source_rgb, (W, H), interpolation=cv2.INTER_AREA)
    )
    quant_rgb = composite_stack_rgb(out_masks, colors_b2f)
    s_sac = compute_detail_sacrifice_map(src_aligned, quant_rgb, ppm_f)
    lab_src = _rgb_to_lab(src_aligned)
    kappa_map, theta_flow_map = _compute_structure_tensor_flow(lab_src[..., 0], ppm_f)

    # Pre-infill Joy Xtra cut-time budget throttling
    base_path_m, base_lifts = _estimate_stack_cut_metrics(out_masks, ppm_f)
    t0_min = (
        float(pre_cut_time_min)
        if pre_cut_time_min is not None
        else float(estimate_cut_time_min_raw(base_path_m, base_lifts, n_layers))
    )
    n_budget = min(int(max_cutouts), max(0, int(math.floor((float(max_cut_time_min) - t0_min) * 60.0 / 0.80))))

    base_keepout, eye_cores = _rasterize_keepout_regions(
        (H, W),
        ppm_f,
        text_boxes=text_boxes,
        pen_draw_paths=pen_draw_paths,
        water_mask=water_mask,
        aperture_mask=aperture_mask,
        face_eye_mask=face_eye_mask,
        keepout_masks=keepout_masks,
        lab_src=lab_src,
        auto_detect_faces=auto_detect_faces,
    )

    if n_budget <= 0:
        return out_masks, {
            "carved_count": 0,
            "slabs_evaluated": 0,
            "slabs_carved": 0,
            "est_cut_time_before_min": round(t0_min, 2),
            "est_cut_time_after_min": round(t0_min, 2),
            "motif_counts": {},
            "s_sac": s_sac,
            "keepout_mask": base_keepout,
            "per_layer_stats": [],
        }

    layer_labs = [_color_to_lab(c) for c in colors_b2f]
    k_open_peel = _disk_kernel(0.84 * ppm_f)
    k_foam = _disk_kernel(max(foam_keepout_mm, 2.4) * ppm_f)
    k_web_pad = _disk_kernel((max(min_web_mm, 1.85) + 0.45) * ppm_f)
    min_web_px = max(min_web_mm, 1.85) * ppm_f

    # Track live perimeter & lifts to keep Joy Xtra cut time strictly <= max_cut_time_min (<=25 min)
    cur_path_m = base_path_m
    cur_lifts = base_lifts
    total_carved = 0
    slabs_evaluated = 0
    slabs_carved = 0
    motif_counts: Dict[str, int] = {}
    per_layer_stats: List[Dict[str, Any]] = []

    occ_above = np.zeros((H, W), dtype=bool)
    for k in range(n_layers - 1, 0, -1):
        vis_k = out_masks[k] & (~occ_above)
        foam_landing = cv2.dilate(occ_above.astype(np.uint8), k_foam) > 0 if occ_above.any() else np.zeros((H, W), dtype=bool)
        occ_above |= out_masks[k]

        if total_carved >= n_budget or not vis_k.any():
            continue

        # Harmonious reveal contrast check against direct backing sheet k - 1
        dE_reveal = float(np.linalg.norm(layer_labs[k] - layer_labs[k - 1]))
        if not (10.0 <= dE_reveal <= 52.0):
            continue

        back_solid = _padded_edt(out_masks[k - 1]) >= (1.0 * ppm_f)
        layer_keepout = base_keepout | foam_landing
        n_cc, cc, st, _ = cv2.connectedComponentsWithStats(vis_k.astype(np.uint8), connectivity=8)

        layer_carved = 0
        for cid in range(1, n_cc):
            if total_carved >= n_budget:
                break
            area_px = int(st[cid, cv2.CC_STAT_AREA])
            area_mm2 = float(area_px) / ppm2
            if area_mm2 < min_slab_mm2:
                continue

            comp = cc == cid
            slabs_evaluated += 1
            # Never perforate a portrait head/body slab whose visible surface directly hosts the eyes
            if eye_cores.any() and (comp & eye_cores).any():
                continue

            d_max_mm = 2.0 * float(_padded_edt(comp).max()) / ppm_f
            if d_max_mm < float(min_slab_diam_mm):
                continue

            mean_sac = float(s_sac[comp].mean())
            if require_sacrifice and mean_sac < float(min_sacrifice_mean):
                continue

            # Carvable safe core: strictly away from sheet edge, slab edge, foam zones, & semantic keepout
            c_safe = (
                (_padded_edt(out_masks[k]) >= 3.2 * ppm_f)
                & (_padded_edt(comp) >= 2.4 * ppm_f)
                & back_solid
                & (~layer_keepout)
            )
            if not c_safe.any():
                continue

            lab_safe = lab_src[c_safe]
            mean_l_safe = float(lab_safe[:, 0].mean())
            mean_c_safe = float(np.hypot(lab_safe[:, 1], lab_safe[:, 2]).mean())
            sw_l = float(layer_labs[k][0])
            sw_c = float(math.hypot(float(layer_labs[k][1]), float(layer_labs[k][2])))
            is_auto_style = str(filigree_style or "auto").strip().lower() == "auto"

            # Skip dark low-chroma geologic/alpine rock/shadow slabs cleanly (zero floating scratches or lone specks!).
            # In automatic mode, restrict stamped cut-infill strictly to genuine chromatic foliage / organic bokeh slabs.
            if (mean_l_safe < 44.0 and mean_c_safe < 13.0) or (sw_l < 40.0 and sw_c < 10.0 and mean_c_safe < 14.5):
                if is_auto_style:
                    continue
            if is_auto_style and (mean_c_safe < 14.0 or mean_l_safe < 32.0):
                continue

            motif_kind = _select_slab_motif(
                filigree_style,
                kappa_map[c_safe],
                theta_flow_map[c_safe],
                mean_l=mean_l_safe,
                mean_c=mean_c_safe,
                swatch_lab=layer_labs[k],
            )
            if motif_kind == "none":
                continue

            avail = c_safe.copy()
            slab_carved_px = 0
            slab_max_px = int(round(float(max_carved_frac) * area_px))
            slab_cutout_cap = n_budget
            slab_cutouts = 0
            slab_mask_snap = out_masks[k].copy()
            slab_path_snap = cur_path_m
            slab_lifts_snap = cur_lifts
            slab_total_snap = total_carved
            edt_mk = _padded_edt(out_masks[k])
            k_clear_pad = k_web_pad

            # Greedy EDT-peak packing guided by S_sac and local flow orientation theta_flow
            max_attempts = min(140, (n_budget - total_carved) * 4)
            for _ in range(max_attempts):
                if total_carved >= n_budget or slab_cutouts >= slab_cutout_cap or slab_carved_px >= slab_max_px:
                    break
                edt_av_mm = _padded_edt(avail) / ppm_f
                min_peak_r = 1.9
                if float(edt_av_mm.max()) < min_peak_r:
                    break

                # Weight EDT peaks by source detail-sacrifice intensity
                sac_w = s_sac if require_sacrifice else np.maximum(s_sac, 0.45)
                prio = np.where(avail & (edt_av_mm >= min_peak_r), sac_w * np.minimum(1.0, edt_av_mm / 4.5), -1.0)
                flat_idx = int(np.argmax(prio))
                if prio.flat[flat_idx] <= 0.0:
                    break
                cy_i, cx_i = divmod(flat_idx, W)
                r_loc_mm = float(edt_av_mm[cy_i, cx_i])
                ang_deg = float(theta_flow_map[cy_i, cx_i])

                # Organic varied botanical/foliage scale driven smoothly by local clearance & sacrifice
                var_s = 0.88 + 0.24 * float(s_sac[cy_i, cx_i])
                ry_mm = float(np.clip(0.38 * r_loc_mm * var_s, 1.15, 2.15))
                rx_mm = float(np.clip(0.80 * r_loc_mm * var_s, 2.50, 4.80))

                motif_m, perim_px = _stamp_zero_hairpin_motif(
                    (H, W), float(cx_i), float(cy_i), ang_deg, rx_mm * ppm_f, ry_mm * ppm_f, motif_kind
                )
                m_px = int(motif_m.sum())
                if m_px == 0 or (float(m_px) / ppm2) < 4.5:
                    avail[max(0, cy_i - 4) : min(H, cy_i + 5), max(0, cx_i - 4) : min(W, cx_i + 5)] = False
                    continue

                # Must remain strictly inside c_safe (0% intrusion into hero/foam/water/window keepout!)
                if (motif_m & (~c_safe)).any() or (slab_carved_px + m_px) > slab_max_px:
                    avail[max(0, cy_i - 5) : min(H, cy_i + 6), max(0, cx_i - 5) : min(W, cx_i + 6)] = False
                    continue

                # Enforce Joy Xtra live cut-time ceiling
                added_m = (perim_px / ppm_f) / 1000.0
                proj_time = float(estimate_cut_time_min_raw(cur_path_m + added_m, cur_lifts + 1, n_layers))
                if proj_time > float(max_cut_time_min):
                    total_carved = n_budget
                    break

                # Enforce >=1.85 mm web wall clearance + single-CC + peel-integrity check
                if float(edt_mk[motif_m].min()) < min_web_px:
                    avail &= ~(cv2.dilate(motif_m.astype(np.uint8), _disk_kernel(1.4 * ppm_f)) > 0)
                    continue

                trial_k = out_masks[k] & (~motif_m)
                if not _is_peel_safe_single_cc(trial_k, ppm_f, k_open_peel):
                    avail &= ~(cv2.dilate(motif_m.astype(np.uint8), _disk_kernel(1.4 * ppm_f)) > 0)
                    continue

                # Commit cutout atomically
                out_masks[k] = trial_k
                edt_mk = _padded_edt(out_masks[k])
                avail &= ~(cv2.dilate(motif_m.astype(np.uint8), k_clear_pad) > 0)
                cur_path_m += added_m
                cur_lifts += 1
                slab_carved_px += m_px
                slab_cutouts += 1
                layer_carved += 1
                total_carved += 1
                motif_counts[motif_kind] = motif_counts.get(motif_kind, 0) + 1

            # Never leave a single orphaned stray speck on an auto-infill slab (coherent foliage needs >=2 cutouts)
            if is_auto_style and slab_cutouts == 1:
                out_masks[k] = slab_mask_snap
                cur_path_m = slab_path_snap
                cur_lifts = slab_lifts_snap
                total_carved = slab_total_snap
                layer_carved = max(0, layer_carved - 1)
                motif_counts[motif_kind] = max(0, motif_counts.get(motif_kind, 1) - 1)
                if motif_counts.get(motif_kind, 0) == 0:
                    motif_counts.pop(motif_kind, None)
                slab_cutouts = 0

            if slab_cutouts > 0:
                slabs_carved += 1
                per_layer_stats.append({
                    "layer_idx": int(k),
                    "slab_area_mm2": round(area_mm2, 1),
                    "mean_sacrifice": round(mean_sac, 3),
                    "motif": motif_kind,
                    "cutouts": int(slab_cutouts),
                    "carved_frac": round(float(slab_carved_px) / max(float(area_px), 1.0), 4),
                    "dE_reveal": round(dE_reveal, 2),
                })

    t_after_min = float(estimate_cut_time_min_raw(cur_path_m, cur_lifts, n_layers))
    return out_masks, {
        "carved_count": int(total_carved),
        "slabs_evaluated": int(slabs_evaluated),
        "slabs_carved": int(slabs_carved),
        "est_cut_time_before_min": round(t0_min, 2),
        "est_cut_time_after_min": round(t_after_min, 2),
        "cutout_budget_cap": int(n_budget),
        "motif_counts": motif_counts,
        "s_sac": s_sac,
        "keepout_mask": base_keepout,
        "per_layer_stats": per_layer_stats,
    }
