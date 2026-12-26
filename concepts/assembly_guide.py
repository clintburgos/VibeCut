"""Own foam-tape placement planning, 2.5D/3D previews, BOM estimation, and printable assembly blueprints."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from contracts import (
    CARDSTOCK_PACKS,
    CRICUT_FINISH_MATERIAL_MAP,
    DEFAULT_ZONE_FOAM_MM,
    MAX_STACK_HEIGHT_MM,
    VALID_STYLE_PROFILES,
    normalize_hex_color,
    normalize_palette_finishes,
    normalize_paper_finish,
    swatch_name_for_hex,
)
from vendor.py.assembly_guide_v2 import compute_human_foam_placements, render_blueprint_v2
from vendor.py.bom_cost_estimator import estimate_project_bom
from vendor.py.cardstock_swatches_v2 import match_real_cardstock_72
from vendor.py.interactive_preview import export_interactive_html
from vendor.py.preview_renderer import render_25d_cardstock_v8, render_led_backlight_v2
from vendor.py.registration_and_export import format_cricut_layer_names


def _resolve_swatch_finish(
    swatch: Dict[str, Any],
    fin_map: Dict[str, str],
) -> Tuple[str, str]:
    """Resolve canonical paper finish and Cricut Joy Xtra material label for one swatch dict."""
    finish = ""
    for key in ("swatch_hex", "orig_hex"):
        raw = swatch.get(key)
        if isinstance(raw, str) and raw.strip():
            try:
                hx = normalize_hex_color(raw)
            except ValueError:
                continue
            if hx in fin_map:
                finish = fin_map[hx]
                break
    if not finish:
        raw_fin = swatch.get("finish")
        if isinstance(raw_fin, str) and raw_fin.strip():
            try:
                finish = normalize_paper_finish(raw_fin)
            except ValueError:
                finish = ""
    if not finish:
        finish = "matte"
    mat_label = CRICUT_FINISH_MATERIAL_MAP.get(finish, CRICUT_FINISH_MATERIAL_MAP["matte"])
    return finish, mat_label


def _annotate_swatches_with_finishes(
    swatches: List[Dict[str, Any]],
    palette_finishes: Optional[Dict[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Return swatch dicts annotated with canonical finish and Cricut material setting."""
    fin_map = normalize_palette_finishes(palette_finishes) or {}
    out: List[Dict[str, Any]] = []
    for s in swatches:
        sc = dict(s)
        fin, mat_label = _resolve_swatch_finish(sc, fin_map)
        sc["finish"] = fin
        sc["cricut_material"] = mat_label
        out.append(sc)
    return out


def plan_foam(
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    ppm: float,
    max_dots: int = 20,
    preserve_colors: bool = False,
    pack_theme: str = "Custom_72_Swatch",
    is_led: bool = False,
    has_frame: bool = True,
    multipiece_layer_indices: Optional[List[int]] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    palette_locked: bool = False,
    style_profile: str = "classic",
    zone_foam_mm: Optional[float] = None,
    sub_stack_bondings: Optional[List[str]] = None,
    depth_zone_ids: Optional[List[int]] = None,
    layer_thicknesses_mm: Optional[List[float]] = None,
    layer_metadata: Optional[List[Any]] = None,
    layer_meta: Optional[List[Any]] = None,
    support_layer_indices: Optional[Dict[int, int]] = None,
    amodal_protected_indices: Optional[Sequence[int]] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], List[str], List[Dict[str, Any]], List[str], List[str]]:
    """Compute zero-bleed foam-tape placements, accurate pack/72-swatch names, and Cricut layer names."""
    eff_layer_meta = layer_metadata if layer_metadata is not None else layer_meta
    if eff_layer_meta:
        if sub_stack_bondings is None:
            cand_ssb = [
                (m.get("sub_stack_bonding") if isinstance(m, dict) else getattr(m, "sub_stack_bonding", None))
                for m in eff_layer_meta
            ]
            if any(v is not None for v in cand_ssb):
                sub_stack_bondings = cand_ssb
        if depth_zone_ids is None:
            cand_dz = [
                (m.get("depth_zone_id") if isinstance(m, dict) else getattr(m, "depth_zone_id", None))
                for m in eff_layer_meta
            ]
            if any(v is not None for v in cand_dz):
                depth_zone_ids = cand_dz
        if layer_thicknesses_mm is None:
            cand_lt = [
                (m.get("layer_thickness_mm") if isinstance(m, dict) else getattr(m, "layer_thickness_mm", None))
                for m in eff_layer_meta
            ]
            if any(v is not None for v in cand_lt):
                layer_thicknesses_mm = cand_lt
    if is_led:
        paper_hex = colors[0] if colors else "#FAF7F0"
        swatches = _annotate_swatches_with_finishes(
            [
                {
                    "layer_idx": i,
                    "orig_hex": paper_hex,
                    "swatch_name": "Warm Ivory (65 lb LED)",
                    "swatch_hex": paper_hex,
                    "swatch_dE": 0.0,
                }
                for i in range(len(masks))
            ],
            palette_finishes=palette_finishes,
        )
        colors_72 = [paper_hex] * len(masks)
        # Strictly perimeter-only strips behind the opaque front-frame border (or outer 5.0mm shadowbox rabbet when frameless!)
        opaque_border = None
        if masks:
            if has_frame:
                opaque_border = masks[-1]
            else:
                h_m, w_m = masks[0].shape
                rabbet_px = max(1, min(int(math.floor(5.0 * float(ppm) + 1e-6)), min(h_m, w_m) // 4))
                rabbet = np.zeros((h_m, w_m), dtype=bool)
                rabbet[:rabbet_px, :] = True
                rabbet[h_m - rabbet_px:, :] = True
                rabbet[:, :rabbet_px] = True
                rabbet[:, w_m - rabbet_px:] = True
                opaque_border = rabbet & (masks[-1] > 0)
        placements, eff_bondings = compute_human_foam_placements(
            masks,
            bondings,
            ppm,
            max_dots=0,
            perimeter_only=True,
            opaque_border_mask=opaque_border,
            sub_stack_bondings=sub_stack_bondings,
            depth_zone_ids=depth_zone_ids,
            zone_foam_mm=zone_foam_mm,
            layer_thicknesses_mm=layer_thicknesses_mm,
            style_profile=style_profile,
        )
        z_mm_list = _extract_layer_z_mm(placements, eff_bondings, len(masks), masks=masks, ppm=ppm)
        for i_p, pl in enumerate(placements):
            if i_p < len(z_mm_list):
                pl["z_mm"] = z_mm_list[i_p]
                if pl.get("stack_height_mm") is not None:
                    pl["stack_height_mm"] = round(max(float(pl["stack_height_mm"]), float(z_mm_list[i_p])), 2)
            if i_p < len(swatches):
                if pl.get("sub_stack_bonding") is not None:
                    swatches[i_p]["sub_stack_bonding"] = pl["sub_stack_bonding"]
                if pl.get("depth_zone_id") is not None:
                    swatches[i_p]["depth_zone_id"] = pl["depth_zone_id"]
                if pl.get("layer_thickness_mm") is not None:
                    swatches[i_p]["layer_thickness_mm"] = pl["layer_thickness_mm"]
        layer_names = [f"L{i:02d}_{'Base' if i == 0 else 'LED'}_Warm_Ivory" for i in range(len(masks))]
        return placements, eff_bondings, swatches, colors_72, layer_names

    pack_lookup: Dict[str, str] = {}
    if pack_theme in CARDSTOCK_PACKS:
        pack_lookup = {hx.upper(): name.replace("_", " ") for name, hx in CARDSTOCK_PACKS[pack_theme]}

    if preserve_colors or palette_locked or pack_lookup:
        swatches = []
        for idx, c in enumerate(colors):
            cu = c.upper()
            if cu in pack_lookup:
                swatches.append({
                    "layer_idx": idx,
                    "orig_hex": cu,
                    "swatch_name": pack_lookup[cu],
                    "swatch_hex": cu,
                    "swatch_dE": 0.0,
                })
            else:
                known_name = swatch_name_for_hex(cu)
                if (preserve_colors or palette_locked) and known_name:
                    swatches.append({
                        "layer_idx": idx,
                        "orig_hex": cu,
                        "swatch_name": known_name,
                        "swatch_hex": cu,
                        "swatch_dE": 0.0,
                    })
                elif preserve_colors or palette_locked:
                    swatches.append({
                        "layer_idx": idx,
                        "orig_hex": cu,
                        "swatch_name": f"Custom {cu}",
                        "swatch_hex": cu,
                        "swatch_dE": 0.0,
                    })
                else:
                    sw = dict(match_real_cardstock_72([cu])[0])
                    sw["layer_idx"] = idx
                    swatches.append(sw)
        colors_72 = [s["swatch_hex"] for s in swatches]
    else:
        swatches = match_real_cardstock_72(colors)
        colors_72 = [s["swatch_hex"] for s in swatches]

    swatches = _annotate_swatches_with_finishes(swatches, palette_finishes=palette_finishes)
    if eff_layer_meta:
        for idx_s, sw in enumerate(swatches):
            if idx_s < len(eff_layer_meta):
                lm = eff_layer_meta[idx_s]
                lm_fin = lm.get("paper_finish") if isinstance(lm, dict) else getattr(lm, "paper_finish", None)
                if lm_fin and not palette_finishes:
                    try:
                        n_fin = normalize_paper_finish(str(lm_fin))
                        sw["finish"] = n_fin
                        sw["cricut_material"] = CRICUT_FINISH_MATERIAL_MAP.get(n_fin, CRICUT_FINISH_MATERIAL_MAP["matte"])
                    except ValueError:
                        pass

    placements, eff_bondings = compute_human_foam_placements(
        masks,
        bondings,
        ppm,
        max_dots=max_dots,
        multipiece_layer_indices=multipiece_layer_indices,
        sub_stack_bondings=sub_stack_bondings,
        depth_zone_ids=depth_zone_ids,
        zone_foam_mm=zone_foam_mm,
        layer_thicknesses_mm=layer_thicknesses_mm,
        style_profile=style_profile,
    )
    z_mm_list = _extract_layer_z_mm(placements, eff_bondings, len(masks), masks=masks, ppm=ppm)
    for i_p, pl in enumerate(placements):
        if i_p < len(z_mm_list):
            pl["z_mm"] = z_mm_list[i_p]
            if pl.get("stack_height_mm") is not None:
                pl["stack_height_mm"] = round(max(float(pl["stack_height_mm"]), float(z_mm_list[i_p])), 2)
        if support_layer_indices and i_p in support_layer_indices:
            p_host = int(support_layer_indices[i_p])
            if 0 <= p_host < i_p and pl.get("mount_host_layer") is None:
                pl["mount_host_layer"] = p_host
        if i_p < len(swatches):
            if pl.get("sub_stack_bonding") is not None:
                swatches[i_p]["sub_stack_bonding"] = pl["sub_stack_bonding"]
            if pl.get("depth_zone_id") is not None:
                swatches[i_p]["depth_zone_id"] = pl["depth_zone_id"]
            if pl.get("layer_thickness_mm") is not None:
                swatches[i_p]["layer_thickness_mm"] = pl["layer_thickness_mm"]
    layer_names = format_cricut_layer_names(swatches, eff_bondings)
    return placements, eff_bondings, swatches, colors_72, layer_names


def _seal_display_pinholes(
    masks: List[np.ndarray],
    ppm: float,
    pin_centers_mm: Optional[List[Tuple[float, float]]] = None,
) -> List[np.ndarray]:
    """Fill explicit registration pinholes for clean display previews without mutating cut masks."""
    if not pin_centers_mm:
        return [(m > 0).copy() for m in masks]
    H, W = masks[0].shape
    r_seal = max(2, int(round(1.3 * float(ppm))))
    r_outer = r_seal + max(2, int(round(0.6 * float(ppm))))
    out = []
    for m in masks:
        mc = (m > 0).astype(np.uint8, copy=True)
        for px_mm, py_mm in pin_centers_mm:
            cx = int(round(float(px_mm) * float(ppm)))
            cy = int(round(float(py_mm) * float(ppm)))
            if 0 <= cx < W and 0 <= cy < H:
                ring = mc[max(0, cy - r_outer):min(H, cy + r_outer + 1), max(0, cx - r_outer):min(W, cx + r_outer + 1)]
                if ring.size > 0 and ring.mean() > 0.60:
                    cv2.circle(mc, (cx, cy), r_seal, 1, -1)
        out.append(mc.astype(bool))
    return out


def _extract_layer_z_mm(
    placements: List[Dict[str, Any]],
    bondings: List[str],
    n_layers: int,
    masks: Optional[List[np.ndarray]] = None,
    ppm: Optional[float] = None,
) -> List[float]:
    """Derive per-layer top-surface Z height (mm) from placements without extra imports.

    When ``masks`` are provided, enforces topological overlap monotonicity so a higher-index
    non-acetate layer (especially multi-piece FLAT_GLUE appliques whose pieces straddle multiple
    hosts) is never assigned a Z height <= an earlier layer it physically overlaps.
    """
    z_mm_list: List[float] = []
    ppm_safe = max(float(ppm or 5.0), 1.0)
    bool_masks: Optional[List[np.ndarray]] = None
    if masks is not None and len(masks) >= n_layers:
        bool_masks = [np.asarray(masks[k]) > 0 for k in range(n_layers)]

    for i in range(n_layers):
        p = placements[i] if i < len(placements) else {}
        bond = str(p.get("bonding") or (bondings[i] if i < len(bondings) else "FOAM_TAPE"))
        paper_t = float(p.get("layer_thickness_mm") or 0.25)
        ssb_u = str(p.get("sub_stack_bonding") or "").strip().upper()
        adh_t = 0.05 if (i > 0 and ssb_u == "ADHESIVE_SHEET" and bond != "FOAM_TAPE") else 0.0
        step_t = paper_t + adh_t
        if "z_mm" in p and p["z_mm"] is not None:
            z = float(p["z_mm"])
        elif i == 0 or bond in ("BASE", "BASE_SHEET"):
            z = paper_t
        else:
            host = p.get("mount_host_layer")
            if host is not None and 0 <= int(host) < len(z_mm_list):
                hz = z_mm_list[int(host)]
            else:
                hz = z_mm_list[-1] if z_mm_list else paper_t
            sp = int(p.get("spacer_layers", 1 if bond == "FOAM_TAPE" else 0))
            zone_mm = float(p.get("zone_foam_mm") or 0.80)
            foam_gap = float(p.get("foam_gap_mm")) if p.get("foam_gap_mm") is not None else (zone_mm * max(1, sp))
            if bond == "FOAM_TAPE":
                z = hz + foam_gap + paper_t
            elif bond == "SHAKER_WALL_2X":
                z = hz + 1.60 + paper_t
            elif bond == "ACETATE_GLUE":
                z = hz + 0.15
            else:
                z = hz + step_t

        if bool_masks is not None and i > 0 and bond != "ACETATE_GLUE":
            m_i = bool_masks[i]
            area_i = int(np.count_nonzero(m_i))
            if area_i > 0:
                min_ov_px = min(
                    max(3, int(round(0.08 * (ppm_safe ** 2)))),
                    max(1, area_i // 2),
                )
                for j in range(i):
                    pj = placements[j] if j < len(placements) else {}
                    bj = str(pj.get("bonding") or (bondings[j] if j < len(bondings) else "FOAM_TAPE"))
                    if bj == "ACETATE_GLUE":
                        continue
                    m_j = bool_masks[j]
                    if m_j.shape == m_i.shape and int(np.count_nonzero(m_i & m_j)) >= min_ov_px:
                        z = max(z, z_mm_list[j] + step_t)

        z_mm_list.append(round(z, 3))
    return z_mm_list


def render_previews(
    project_id: str,
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    swatches: List[Dict[str, Any]],
    placements: List[Dict[str, Any]],
    pen_draw_paths: List[Dict[str, Any]],
    ppm: float,
    mfg: Dict[str, Any],
    svg_path: Path,
    out_dir: Path,
    mats: int = 0,
    is_led: bool = False,
    pin_centers_mm: Optional[List[Tuple[float, float]]] = None,
    multipiece_layers: Optional[List[Dict[str, Any]]] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    layer_metadata: Optional[List[Any]] = None,
    layer_meta: Optional[List[Any]] = None,
    support_layer_indices: Optional[Dict[int, int]] = None,
    amodal_protected_indices: Optional[Sequence[int]] = None,
    true_aperture_bboxes_px: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Render 2.5D preview PNG, printable foam-tape blueprint PNG, 3D explorer HTML, and BOM metrics."""
    swatches_eff = _annotate_swatches_with_finishes(swatches, palette_finishes=palette_finishes)
    bom = estimate_project_bom(str(svg_path), mats or len(masks), placements, swatches_eff)
    mat_counts: Dict[str, int] = {}
    mat_finishes: List[Dict[str, Any]] = []
    for sw in swatches_eff:
        fin = str(sw.get("finish") or "matte")
        mat_label = str(sw.get("cricut_material") or CRICUT_FINISH_MATERIAL_MAP["matte"])
        mat_counts[mat_label] = mat_counts.get(mat_label, 0) + 1
        mat_finishes.append({
            "layer_idx": int(sw.get("layer_idx", len(mat_finishes))),
            "swatch_name": str(sw.get("swatch_name", "")),
            "swatch_hex": str(sw.get("swatch_hex", "")),
            "finish": fin,
            "cricut_material": mat_label,
        })
    bom["material_finishes"] = mat_finishes
    bom["cricut_materials"] = mat_counts
    mfg_unified = dict(mfg)
    mfg_unified["est_cut_min"] = bom["total_est_min"]
    mfg_unified["mat_swaps"] = int(mats or len(masks))

    disp_masks = _seal_display_pinholes(masks, ppm, pin_centers_mm=pin_centers_mm)
    disp_pens = pen_draw_paths
    # Add clean studio shadow margin around unframed die-cut silhouettes so 2.5D shadows never clip canvas edges
    if not is_led and not pin_centers_mm and disp_masks:
        m0 = disp_masks[0]
        if not (m0[0, :].all() and m0[-1, :].all() and m0[:, 0].all() and m0[:, -1].all()):
            spad = max(12, int(round(5.0 * float(ppm))))
            H0, W0 = m0.shape
            padded_m = []
            for m in disp_masks:
                c = np.zeros((H0 + 2 * spad, W0 + 2 * spad), dtype=bool)
                c[spad:spad + H0, spad:spad + W0] = m > 0
                padded_m.append(c)
            disp_masks = padded_m
            disp_pens = []
            for p in pen_draw_paths:
                pc = dict(p)
                if "polylines_px" in pc:
                    pc["polylines_px"] = [
                        [(float(px) + spad, float(py) + spad) for px, py in poly]
                        for poly in pc["polylines_px"]
                    ]
                disp_pens.append(pc)
    z_mm_list = _extract_layer_z_mm(placements, bondings, len(masks), masks=masks, ppm=ppm)
    if is_led:
        r25_img = render_led_backlight_v2(disp_masks, ppm, led_rgb=(255, 205, 125))
    else:
        spacer_list = [int(p.get("spacer_layers", 1)) for p in placements]
        finishes_list = [str(sw.get("finish") or "matte").lower() for sw in swatches_eff]
        r25_img = render_25d_cardstock_v8(
            disp_masks, colors, bondings, ppm, pen_draw_paths=disp_pens, include_pen=True,
            spacer_layers_list=spacer_list, z_mm_list=z_mm_list, finishes_list=finishes_list,
        )
    prev_png = out_dir / "preview_25d.png"
    cv2.imwrite(str(prev_png), cv2.cvtColor(r25_img, cv2.COLOR_RGB2BGR))

    bp_png = out_dir / "assembly_blueprint.png"
    eff_bp_meta = layer_metadata if layer_metadata is not None else layer_meta
    render_blueprint_v2(
        project_id,
        masks,
        bondings,
        placements,
        swatches_eff,
        r25_img,
        mfg_unified,
        str(bp_png),
        ppm=ppm,
        multipiece_layers=multipiece_layers,
        layer_metadata=eff_bp_meta,
        support_layer_indices=support_layer_indices,
    )

    html_path = out_dir / "3d_explorer.html"
    export_interactive_html(
        project_id, str(svg_path), swatches_eff, bondings, placements, mfg_unified, str(html_path),
        z_mm_list=z_mm_list,
    )

    return {
        "r25_img": r25_img,
        "preview_png": str(prev_png),
        "blueprint_png": str(bp_png),
        "explorer_html": str(html_path),
        "bom": bom,
    }


def advise_foam(
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    ppm: float,
    has_frame: bool = True,
    multipiece_layer_indices: Optional[List[int]] = None,
    mode: str = "shadowbox_framed",
    style_profile: str = "classic",
    zone_foam_mm: Optional[float] = None,
    sub_stack_bondings: Optional[List[str]] = None,
    depth_zone_ids: Optional[List[int]] = None,
    layer_thicknesses_mm: Optional[List[float]] = None,
    precomputed_placements: Optional[List[Dict[str, Any]]] = None,
    precomputed_eff_bondings: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Fast deterministic (<120 ms) foam-tape Z-parallax, overhang demotion, and hideable pad advisor."""
    if not masks:
        return {
            "distinct_foam_z_levels": 0,
            "elevated_foam_layer_count": 0,
            "flat_glue_layer_count": 0,
            "total_stack_height_mm": 0.0,
            "within_stack_height_cap": True,
            "max_stack_height_mm": MAX_STACK_HEIGHT_MM,
            "depth_zone_count": 0,
            "z_mm_by_layer": [],
            "hideable_pad_counts": [],
            "demotions": [],
            "parallax_ok": False,
        }
    p = max(float(ppm), 1e-3)
    is_led = str(mode) == "led_lightbox"
    opaque_border = None
    if is_led and masks:
        if has_frame:
            opaque_border = masks[-1]
        else:
            h_m, w_m = masks[0].shape
            rabbet_px = max(1, min(int(math.floor(5.0 * p + 1e-6)), min(h_m, w_m) // 4))
            rabbet = np.zeros((h_m, w_m), dtype=bool)
            rabbet[:rabbet_px, :] = True
            rabbet[h_m - rabbet_px:, :] = True
            rabbet[:, :rabbet_px] = True
            rabbet[:, w_m - rabbet_px:] = True
            opaque_border = rabbet & (masks[-1] > 0)

    if precomputed_placements is not None and precomputed_eff_bondings is not None:
        placements = precomputed_placements
        eff_bondings = list(precomputed_eff_bondings)
    else:
        placements, eff_bondings = compute_human_foam_placements(
            masks,
            bondings,
            p,
            max_dots=20,
            perimeter_only=is_led,
            opaque_border_mask=opaque_border,
            multipiece_layer_indices=multipiece_layer_indices,
            sub_stack_bondings=sub_stack_bondings,
            depth_zone_ids=depth_zone_ids,
            zone_foam_mm=zone_foam_mm,
            layer_thicknesses_mm=layer_thicknesses_mm,
            style_profile=style_profile,
        )
    z_mm_by_layer = _extract_layer_z_mm(placements, eff_bondings, len(masks), masks=masks, ppm=p)
    dz_set = {
        pl.get("depth_zone_id")
        for pl in placements
        if pl.get("depth_zone_id") is not None
    }
    foam_z_levels = sorted({
        round(float(z_mm_by_layer[i]), 3)
        for i, b in enumerate(eff_bondings)
        if b in ("BASE_SHEET", "BASE", "FOAM_TAPE", "SHAKER_WALL_2X")
    })
    elevated_count = sum(1 for b in eff_bondings if b in ("FOAM_TAPE", "SHAKER_WALL_2X"))
    flat_glue_count = sum(1 for b in eff_bondings if b == "FLAT_GLUE")
    total_height = round(max(z_mm_by_layer) if z_mm_by_layer else 0.0, 3)

    hideable_pad_counts: List[int] = []
    demotions: List[Dict[str, Any]] = []
    for i, pl in enumerate(placements):
        strips = pl.get("strips", [])
        pads = list(pl.get("pads", [])) + [st for st in strips if st.get("side") == "Pad"]
        dots = list(pl.get("dots", []))
        hideable_pad_counts.append(len(pads) + len(dots))

        req_b = bondings[i] if i < len(bondings) else "FOAM_TAPE"
        eff_b = eff_bondings[i] if i < len(eff_bondings) else req_b
        if (req_b == "FOAM_TAPE" and eff_b == "FLAT_GLUE") or pl.get("demotion_reason"):
            host = pl.get("mount_host_layer")
            over_air_px = int(pl.get("foam_over_air_px", 0))
            reason = str(
                pl.get("demotion_reason")
                or ("foam_over_air_overhang" if over_air_px > 0 else "insufficient_hideable_foam_zone")
            )
            m_i = masks[i] > 0
            if host is not None and 0 <= int(host) < len(masks) and over_air_px > 0:
                diff_m = m_i & (~(masks[int(host)] > 0))
                ys, xs = np.where(diff_m if diff_m.any() else m_i)
            else:
                ys, xs = np.where(m_i)
            cx_mm = round(float(xs.mean()) / p, 2) if len(xs) > 0 else 0.0
            cy_mm = round(float(ys.mean()) / p, 2) if len(ys) > 0 else 0.0
            demotions.append({
                "layer_idx": i,
                "requested_bonding": req_b,
                "effective_bonding": eff_b,
                "reason": reason,
                "x_mm": cx_mm,
                "y_mm": cy_mm,
                "foam_over_air_px": over_air_px,
            })

    if str(mode) in ("shadowbox_framed", "photo_shadowbox"):
        parallax_ok = len(foam_z_levels) >= 3 and elevated_count >= 2
    else:
        parallax_ok = len(foam_z_levels) >= 2

    return {
        "distinct_foam_z_levels": len(foam_z_levels),
        "elevated_foam_layer_count": elevated_count,
        "flat_glue_layer_count": flat_glue_count,
        "total_stack_height_mm": total_height,
        "within_stack_height_cap": bool(total_height <= MAX_STACK_HEIGHT_MM),
        "max_stack_height_mm": MAX_STACK_HEIGHT_MM,
        "depth_zone_count": len(dz_set),
        "z_mm_by_layer": z_mm_by_layer,
        "hideable_pad_counts": hideable_pad_counts,
        "demotions": demotions,
        "parallax_ok": parallax_ok,
    }
