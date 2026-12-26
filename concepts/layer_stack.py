"""Own ordered cardstock layer masks, color swatches, and text/eyelet geometry in isolation from framing or export."""
from __future__ import annotations

from dataclasses import replace
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_fill_holes, distance_transform_edt
from shapely.geometry import Polygon
from shapely.ops import unary_union

from contracts import (
    CARDSTOCK_72_SWATCHES,
    CARDSTOCK_PACKS,
    CUTTABLE_TEXT_RE,
    DEFAULT_ZONE_FOAM_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    JOY_XTRA_MAX_H_MM,
    PLACEMENT_GUIDE_HEX,
    PT_PER_MM,
    VALID_FONT_STYLES,
    VALID_LETTERING_MODES,
    clamp_diecut_bounds,
    normalize_custom_palette,
    normalize_hex_color,
    normalize_layer_color_overrides,
    normalize_paper_finish,
    swatch_name_for_hex,
    total_layer_overhead,
)
from vendor.py.cardstock_swatches_v2 import CARDSTOCK_72, match_real_cardstock_72
from vendor.py.converters import (
    _assign_physical_bondings,
    compress_stack_detail_preserving,
    compress_stack_preserving_multipiece,
    get_converter,
    list_converters,
)
from vendor.py.geom_ops import _keep_largest_cc, _smooth_dilate, make_aperture_mask_v2
from vendor.py.hybrid_plane_csg import (
    _sdf_subpixel_rings_mm,
    condition_organic_silhouette_16ppm,
    punch_backed_windows_multi_layer,
    punch_registration_pinholes_in_planes,
)
from vendor.py.layered_text_welder_v2 import (
    _count_interior_holes,
    _count_real_interior_holes,
    _enforce_min_aperture_gaps,
    _ensure_punctuation_dot_separation,
    _fill_subkerf_aa_holes,
    _load_font_safe,
    _min_inter_cc_gap_mm,
    _render_clean_text_mask,
    _split_double_quote_ticks,
    _thicken_hairline_glyph_strokes,
    _upsize_punctuation_dots,
    build_stencil_plaque_layer,
    extract_placement_guide_polylines,
    measure_raw_counter_holes,
    normalize_font_style_name,
    reinforce_glyph_pinches,
    reinforce_stencil_sheet_webs,
    validate_cuttable_glyph_mask,
    validate_stencil_plaque_mask,
)
from vendor.py.palette_theme_engine import remap_stack_graph_colored
from vendor.py.shadowbox_swarm_personas import synthesize_hybrid_interior_planes
from vendor.py.universal_text_protection import weld_unified_banner_onto_craft


def _has_banner_placement_guides(masks: List[np.ndarray], pen_draw_paths: List[Dict[str, Any]]) -> bool:
    """Return True when pen_draw_paths contains banner placement guides anchored on masks[-2]."""
    if len(masks) < 3 or not pen_draw_paths:
        return False
    plaque_idx = len(masks) - 2
    guide_hex = PLACEMENT_GUIDE_HEX.upper()
    return any(
        int(p.get("host_layer_idx", -1)) == plaque_idx and str(p.get("color", "")).upper() == guide_hex
        for p in pen_draw_paths
    )


def _is_stencil_banner_text_layer(masks: List[np.ndarray]) -> bool:
    """Return True when masks[-1] is a 1-piece stencil-cutout sheet matching masks[-2]'s plaque contour with letter apertures."""
    if len(masks) < 3:
        return False
    top_b = masks[-1] > 0
    plq_b = masks[-2] > 0
    if not top_b.any() or not plq_b.any():
        return False
    if int(cv2.connectedComponents(top_b.astype(np.uint8), connectivity=8)[0] - 1) != 1:
        return False
    if float((top_b & (~plq_b)).sum()) / float(top_b.sum()) > 0.02:
        return False
    holes = binary_fill_holes(top_b) & (~top_b)
    if not holes.any():
        return False
    return int(cv2.connectedComponents(holes.astype(np.uint8), connectivity=8)[0] - 1) >= 1


def _has_welded_banner_text_layer(masks: List[np.ndarray], pen_draw_paths: List[Dict[str, Any]]) -> bool:
    """Return True when masks[-1] is a welded stencil or loose-letter banner sitting on masks[-2]."""
    if _is_stencil_banner_text_layer(masks):
        return True
    if _has_banner_placement_guides(masks, pen_draw_paths):
        return True
    if len(masks) < 3:
        return False
    top_b = masks[-1] > 0
    plq_b = masks[-2] > 0
    if not top_b.any() or not plq_b.any():
        return False
    if float((top_b & (~plq_b)).sum()) / float(top_b.sum()) > 0.02:
        return False
    n_cc, _ = cv2.connectedComponents(top_b.astype(np.uint8), connectivity=8)
    return int(n_cc) >= 3


def _resolve_hex_finish(
    hex_color: str,
    palette_finishes: Optional[Dict[str, str]] = None,
) -> str:
    """Resolve canonical paper finish ('matte'|'glitter'|...) for a layer hex color."""
    if not palette_finishes or not isinstance(palette_finishes, dict):
        return "matte"
    try:
        hx = normalize_hex_color(hex_color)
    except Exception:
        hx = str(hex_color or "").strip().upper()
    raw = palette_finishes.get(hx) or palette_finishes.get(hx.lower())
    if not raw:
        return "matte"
    try:
        return normalize_paper_finish(raw)
    except Exception:
        return "matte"


def _ensure_welded_banner_cuttable(
    masks: List[np.ndarray],
    pen_draw_paths: List[Dict[str, Any]],
    ppm: float,
    *,
    force_check: bool = False,
    min_neck_mm: Optional[float] = None,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Enforce exact-EDT Gate #10 peel safety on welded stencil or loose-letter text after bounds clamping."""
    if not masks or float(ppm) <= 0.0:
        return masks, pen_draw_paths
    eff_stencil_neck = max(1.06, float(min_neck_mm)) if min_neck_mm is not None else 1.09
    if _is_stencil_banner_text_layer(masks):
        top_s = masks[-1] > 0
        clip_s = (masks[-2] > 0) if len(masks) >= 2 else None
        reinf_s = reinforce_stencil_sheet_webs(
            top_s,
            clip_s,
            float(ppm),
            min_neck_mm=eff_stencil_neck,
            min_comp_area_mm2=0.22,
            min_aperture_mm2=2.2,
        )
        if np.array_equal(reinf_s, top_s):
            return masks, pen_draw_paths
        out_s = list(masks)
        out_s[-1] = reinf_s
        return out_s, pen_draw_paths
    if not force_check and not _has_welded_banner_text_layer(masks, pen_draw_paths):
        return masks, pen_draw_paths
    top_m = masks[-1]
    eff_glyph_neck = max(1.06, float(min_neck_mm)) if min_neck_mm is not None else 1.12
    if validate_cuttable_glyph_mask(
        top_m, float(ppm), min_neck_mm=eff_glyph_neck, min_max_w_mm=1.80, min_area_mm2=10.0, min_comp_area_mm2=1.05
    ):
        return masks, pen_draw_paths
    clip_m = masks[-2] if len(masks) >= 2 else None
    reinf = reinforce_glyph_pinches(top_m, float(ppm), min_neck_mm=eff_glyph_neck, clip_mask=clip_m)
    min_post_glyph_neck = max(1.02, float(GLITTER_MIN_PEEL_NECK_MM) if (min_neck_mm is not None and float(min_neck_mm) >= float(GLITTER_MIN_PEEL_NECK_MM) - 1e-6) else 1.02)
    if not validate_cuttable_glyph_mask(
        reinf, float(ppm), min_neck_mm=min_post_glyph_neck, min_max_w_mm=1.80, min_area_mm2=10.0, min_comp_area_mm2=1.05
    ):
        raise ValueError(
            "Custom text contains delicate diacritics or strokes too thin to cut cleanly at this size; "
            "try a larger size or simpler characters."
        )
    if np.array_equal(reinf, top_m > 0):
        return masks, pen_draw_paths
    out_m = list(masks)
    out_m[-1] = reinf
    if not _has_banner_placement_guides(masks, pen_draw_paths):
        return out_m, pen_draw_paths
    plaque_idx = len(out_m) - 2
    guide_hex = PLACEMENT_GUIDE_HEX.upper()
    refreshed_guides = extract_placement_guide_polylines(reinf, float(ppm), host_layer_idx=plaque_idx)
    kept_pens = [
        p
        for p in pen_draw_paths
        if not (int(p.get("host_layer_idx", -1)) == plaque_idx and str(p.get("color", "")).upper() == guide_hex)
    ]
    return out_m, kept_pens + refreshed_guides


def assign_physical_bondings(masks: List[np.ndarray], ppm: float, mode: str) -> List[str]:
    """Assign physically honest BASE_SHEET / FOAM_TAPE / FLAT_GLUE bondings for an interior cardstock stack."""
    return _assign_physical_bondings(masks, float(ppm), mode)


def available_converters() -> List[Dict[str, str]]:
    """Return metadata for all pluggable ConverterBackend implementations."""
    return list_converters()


def supports_interior_relief(converter_id: str) -> bool:
    """Return True when the selected ConverterBackend requests frame-aligned interior relief carving."""
    return bool(getattr(get_converter(converter_id), "supports_interior_relief", False))


def finish_diecut_halo(
    converter_id: str,
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    ppm: float,
    max_w_mm: Optional[float] = None,
    max_h_mm: Optional[float] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    min_neck_mm: Optional[float] = None,
) -> Tuple[List[np.ndarray], List[str], List[str], List[Dict[str, Any]], float, int, int]:
    """Run backend die-cut halo finishing, enforce requested/Joy Xtra bounds, and return stack, pens, ppm, and (dx, dy)."""
    out_m, out_c, out_b, out_p, new_ppm, dx, dy = get_converter(converter_id).finish_diecut_halo(
        masks,
        colors,
        bondings,
        pen_draw_paths,
        float(ppm),
        max_w_mm=max_w_mm,
        max_h_mm=max_h_mm,
    )
    new_ppm_f = float(new_ppm)
    if out_m and new_ppm_f > 0.0:
        nh, nw = out_m[0].shape[:2]
        new_ppm_f, out_p = clamp_diecut_bounds(
            nw, nh, new_ppm_f, out_p, max_w_mm=max_w_mm, max_h_mm=max_h_mm
        )
        eff_neck_b = min_neck_mm
        if eff_neck_b is None and out_c and _resolve_hex_finish(out_c[-1], palette_finishes) == "glitter":
            eff_neck_b = float(GLITTER_MIN_PEEL_NECK_MM)
        if new_ppm_f > float(ppm) + 1e-6:
            out_m, out_p = _ensure_welded_banner_cuttable(
                out_m, out_p, new_ppm_f, force_check=False, min_neck_mm=eff_neck_b
            )
    return out_m, out_c, out_b, out_p, new_ppm_f, int(dx), int(dy)


def _classify_swatch_family(r: int, g: int, b: int) -> str:
    """Classify an RGB cardstock swatch into a human-friendly picker family."""
    mx, mn = max(r, g, b), min(r, g, b)
    delta = mx - mn
    if delta < 22 or (mx < 55 and delta < 30):
        return "neutrals"
    if delta < 48 and r >= g >= b:
        return "warm_neutrals"
    if mx == r:
        hue = ((g - b) / max(delta, 1)) % 6.0
    elif mx == g:
        hue = ((b - r) / max(delta, 1)) + 2.0
    else:
        hue = ((r - g) / max(delta, 1)) + 4.0
    deg = hue * 60.0
    if deg < 18.0 or deg >= 330.0:
        return "reds_pinks"
    if deg < 65.0:
        return "oranges_yellows"
    if deg < 165.0:
        return "greens"
    if deg < 255.0:
        return "blues_teals"
    return "purples"


def list_swatch_catalog() -> Dict[str, Any]:
    """Return the full 72-color physical cardstock swatch catalog plus curated packs for UI/API pickers."""
    swatches: List[Dict[str, Any]] = []
    source = CARDSTOCK_72 if len(CARDSTOCK_72) == 72 else list(CARDSTOCK_72_SWATCHES)
    for name, hx in source:
        hx_u = str(hx).upper()
        r, g, b = int(hx_u[1:3], 16), int(hx_u[3:5], 16), int(hx_u[5:7], 16)
        swatches.append({
            "name": name,
            "hex": hx_u,
            "rgb": [r, g, b],
            "group": _classify_swatch_family(r, g, b),
        })
    packs: Dict[str, List[Dict[str, Any]]] = {}
    for pack_id, items in CARDSTOCK_PACKS.items():
        packs[pack_id] = [
            {
                "name": nm.replace("_", " "),
                "hex": hx.upper(),
                "rgb": [int(hx[1:3], 16), int(hx[3:5], 16), int(hx[5:7], 16)],
            }
            for nm, hx in items
        ]
    return {"count": len(swatches), "swatches": swatches, "packs": packs}


def apply_layer_color_overrides(
    colors: Sequence[str],
    layer_color_overrides: Optional[Dict[Any, str]],
) -> List[str]:
    """Apply 0-based layer_idx -> '#RRGGBB' overrides onto a layer color list without mutating the input."""
    out = [str(c).upper() for c in colors]
    norm = normalize_layer_color_overrides(layer_color_overrides)
    if not norm:
        return out
    for idx, hx in norm.items():
        if 0 <= idx < len(out):
            out[idx] = hx
    return out


def _safe_palette_hexes(palette: Optional[Sequence[Any]]) -> List[str]:
    """Normalize 0, 1, or N palette entries into unique '#RRGGBB' strings without 2-color ValueError."""
    if not palette:
        return []
    out: List[str] = []
    seen = set()
    for item in palette:
        try:
            hx = normalize_hex_color(item)
        except Exception:
            continue
        if hx not in seen:
            seen.add(hx)
            out.append(hx)
    return out


def decompose(
    img_rgb: np.ndarray,
    mode: str,
    w_mm: float,
    h_mm: float,
    target_interior_layers: int,
    converter_id: str = "v8_peel_hardened",
    pad_mm: float = 5.0,
    ppm: float = 5.0,
    *,
    adaptation_plan: Optional[Dict[str, Any]] = None,
    allow_multipiece_applique: bool = False,
    enable_pen_accents: bool = False,
    custom_palette: Optional[Sequence[str]] = None,
    palette_locked: bool = False,
    palette_finishes: Optional[Dict[str, str]] = None,
    layer_color_overrides: Optional[Dict[int, str]] = None,
    prompt: str = "",
    peeler_result: Optional[Dict[str, Any]] = None,
    style_profile: str = "classic",
    zone_foam_mm: float = DEFAULT_ZONE_FOAM_MM,
) -> Dict[str, Any]:
    """Decompose an RGB image into pure interior cardstock masks and hex colors via pluggable ConverterBackend."""
    if mode in ("diecut_cake_topper", "diecut_ornament") and img_rgb is not None:
        ih, iw = img_rgb.shape[:2]
        if ih < 1 or iw < 1:
            raise ValueError(f"Invalid image dimensions ({iw}x{ih} px).")
        aspect = float(max(iw, ih)) / float(max(1, min(iw, ih)))
        if aspect > 20.0:
            raise ValueError(
                f"Artwork aspect ratio ({iw}x{ih} px, {aspect:.1f}:1) is too extreme to cut safely as a die-cut craft "
                "(maximum supported aspect ratio is 20:1)."
            )
    backend = get_converter(converter_id)
    safe_pal = _safe_palette_hexes(custom_palette)
    norm_pal = normalize_custom_palette(safe_pal) if len(safe_pal) >= 2 else None
    if converter_id == "semantic_adaptation":
        res = backend.decompose(
            img_rgb,
            mode=mode,
            w_mm=w_mm,
            h_mm=h_mm,
            target_interior_layers=max(3, int(target_interior_layers)),
            pad_mm=pad_mm,
            ppm=ppm,
            adaptation_plan=adaptation_plan,
            allow_multipiece_applique=bool(allow_multipiece_applique),
            enable_pen_accents=bool(enable_pen_accents),
            custom_palette=(safe_pal if (palette_locked and safe_pal) else norm_pal),
            palette_locked=bool(palette_locked),
            palette_finishes=palette_finishes,
            layer_color_overrides=layer_color_overrides,
            prompt=prompt,
            peeler_result=peeler_result,
            style_profile=str(style_profile or "classic"),
        )
        res.setdefault("zone_foam_mm", float(zone_foam_mm))
        if mode != "led_lightbox" and img_rgb is not None and len(res.get("masks") or []) >= 3:
            mp_idxs_dec = [
                int(m["layer_idx"])
                for m in (res.get("multipiece_layers") or [])
                if isinstance(m, dict) and m.get("layer_idx") is not None and int(m.get("piece_count", 0)) > 1
            ]
            punched_m, punched_log = punch_backed_windows_multi_layer(
                res["masks"],
                res.get("colors") or [],
                img_rgb,
                adaptation_plan,
                float(res.get("ppm", ppm)),
                pad_px=int(res.get("pad_px", 0)),
                bondings=res.get("bondings"),
                multipiece_indices=mp_idxs_dec,
                true_aperture_bboxes_px=res.get("true_aperture_bboxes_px"),
                true_aperture_mask=res.get("true_aperture_mask"),
            )
            if punched_log:
                touched = {int(li) for entry in punched_log for li in entry.get("punched_layers", [])}
                res["masks"] = punched_m
                eff_ppm_dec = float(res.get("ppm", ppm))
                tw_dec = float(res.get("target_w_mm", w_mm))
                th_dec = float(res.get("target_h_mm", h_mm))
                mp_set_dec = set(mp_idxs_dec)
                raw_vd = res.get("vector_layer_paths_pt")
                raw_vr = res.get("vector_rings_mm")
                vec_d_list = list(raw_vd) if isinstance(raw_vd, list) else None
                vec_r_list = list(raw_vr) if isinstance(raw_vr, list) else None
                vec_d_dict = dict(raw_vd) if isinstance(raw_vd, dict) else None
                vec_r_dict = dict(raw_vr) if isinstance(raw_vr, dict) else None
                for li in sorted(touched):
                    if not (0 <= li < len(punched_m)):
                        continue
                    has_vd = (
                        (vec_d_list is not None and li < len(vec_d_list) and bool(vec_d_list[li]))
                        or (vec_d_dict is not None and bool(vec_d_dict.get(li) or vec_d_dict.get(str(li))))
                    )
                    has_vr = (
                        (vec_r_list is not None and li < len(vec_r_list) and bool(vec_r_list[li]))
                        or (vec_r_dict is not None and bool(vec_r_dict.get(li) or vec_r_dict.get(str(li))))
                    )
                    if not (has_vd or has_vr):
                        continue
                    art = condition_organic_silhouette_16ppm(
                        punched_m[li],
                        w_mm=tw_dec,
                        h_mm=th_dec,
                        src_ppm=eff_ppm_dec,
                        target_ppm=16.0,
                        min_neck_mm=0.0,
                        anchor_to_bottom_or_frame=False,
                        allow_applique_islands=(li in mp_set_dec),
                        fill_hex=(res["colors"][li] if li < len(res.get("colors") or []) else "#3B4A54"),
                        name=f"L{li:02d}_BackedWindow_Punched",
                    )
                    if vec_d_list is not None and li < len(vec_d_list):
                        vec_d_list[li] = str(art.get("d_pt") or "")
                    if vec_d_dict is not None:
                        if li in vec_d_dict:
                            vec_d_dict[li] = str(art.get("d_pt") or "")
                        elif str(li) in vec_d_dict:
                            vec_d_dict[str(li)] = str(art.get("d_pt") or "")
                    if vec_r_list is not None and li < len(vec_r_list):
                        vec_r_list[li] = list(art.get("rings_mm") or [])
                    if vec_r_dict is not None:
                        if li in vec_r_dict:
                            vec_r_dict[li] = list(art.get("rings_mm") or [])
                        elif str(li) in vec_r_dict:
                            vec_r_dict[str(li)] = list(art.get("rings_mm") or [])
                if vec_d_list is not None:
                    res["vector_layer_paths_pt"] = vec_d_list
                elif vec_d_dict is not None:
                    res["vector_layer_paths_pt"] = vec_d_dict
                if vec_r_list is not None:
                    res["vector_rings_mm"] = vec_r_list
                elif vec_r_dict is not None:
                    res["vector_rings_mm"] = vec_r_dict
    else:
        res = backend.decompose(
            img_rgb,
            mode=mode,
            w_mm=w_mm,
            h_mm=h_mm,
            target_interior_layers=max(3, int(target_interior_layers)),
            pad_mm=pad_mm,
            ppm=ppm,
        )
        if palette_locked and len(safe_pal) == 1 and res.get("colors"):
            res["colors"] = [safe_pal[0]] * len(res["colors"])
        elif (norm_pal or (palette_locked and safe_pal)) and mode != "led_lightbox" and res.get("masks") and res.get("colors"):
            res["colors"] = recolor(
                res["masks"],
                res["colors"],
                pack_theme="Custom_72_Swatch",
                pinned_tail=0,
                custom_palette=(safe_pal if palette_locked else norm_pal),
            )
        if layer_color_overrides and res.get("colors"):
            res["colors"] = apply_layer_color_overrides(res["colors"], layer_color_overrides)
        if palette_locked and safe_pal and res.get("colors"):
            locked_set = set(safe_pal)
            res["colors"] = [
                c if c in locked_set else min(safe_pal, key=lambda hx: _hex_delta_e(hx, c))
                for c in res["colors"]
            ]
    res.setdefault("multipiece_layers", [])
    return res


def compress(
    masks: List[np.ndarray],
    colors: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    target_layers: int,
    ppm: float = 5.0,
    mode: str = "shadowbox_framed",
    protected_indices: Optional[Sequence[int]] = None,
    amodal_protected_indices: Optional[Sequence[int]] = None,
    return_kept_indices: bool = False,
) -> Any:
    """Compress interior layers using detail-preserving 72-swatch exact-revealed CIELAB optimization."""
    return compress_stack_detail_preserving(
        masks,
        colors,
        pen_draw_paths,
        target_layers,
        ppm=ppm,
        mode=mode,
        protected_indices=protected_indices,
        amodal_protected_indices=amodal_protected_indices,
        return_kept_indices=return_kept_indices,
    )


def compress_preserving_multipiece(
    masks: List[np.ndarray],
    colors: List[str],
    pen_draw_paths: List[Dict[str, Any]],
    multipiece_layers: Sequence[Dict[str, Any]],
    target_layers: int,
    ppm: float = 5.0,
    mode: str = "shadowbox_framed",
    protected_indices: Optional[Sequence[int]] = None,
    amodal_protected_indices: Optional[Sequence[int]] = None,
    return_kept_indices: bool = False,
) -> Any:
    """Compress structural interior layers while preserving multi-piece FLAT_GLUE appliqué layers intact."""
    return compress_stack_preserving_multipiece(
        masks,
        colors,
        pen_draw_paths,
        multipiece_layers,
        target_layers,
        ppm=ppm,
        mode=mode,
        protected_indices=protected_indices,
        amodal_protected_indices=amodal_protected_indices,
        return_kept_indices=return_kept_indices,
    )


def recolor(
    masks: List[np.ndarray],
    colors: List[str],
    pack_theme: str,
    pinned_tail: int = 0,
    custom_palette: Optional[Sequence[str]] = None,
) -> List[str]:
    """Remap layer colors onto a custom hex palette or owned cardstock pack with adjacency-safe graph coloring."""
    norm_pal = normalize_custom_palette(custom_palette)
    if norm_pal and len(masks) > 0:
        end = len(masks) - pinned_tail if pinned_tail > 0 else len(masks)
        if end <= 0:
            return list(colors)
        pal_pairs = [((swatch_name_for_hex(hx) or f"Custom_{hx[1:]}").replace(" ", "_"), hx) for hx in norm_pal]
        body_hex, _, _, _, _ = remap_stack_graph_colored(
            masks[:end], colors[:end], pal_pairs, adj_thresh_px=50
        )
        return list(body_hex) + list(colors[end:])
    if pack_theme not in CARDSTOCK_PACKS or len(masks) == 0:
        return [s["swatch_hex"] for s in match_real_cardstock_72(colors)]
    end = len(masks) - pinned_tail if pinned_tail > 0 else len(masks)
    if end <= 0:
        return list(colors)
    body_hex, _, _, _, _ = remap_stack_graph_colored(
        masks[:end], colors[:end], CARDSTOCK_PACKS[pack_theme], adj_thresh_px=50
    )
    return list(body_hex) + list(colors[end:])


def _measure_mask_shift(
    old_masks: List[np.ndarray],
    new_masks: List[np.ndarray],
    start_idx: int = 2,
) -> Tuple[int, int]:
    """Measure exact integer (dx, dy) translation applied to interior masks during canvas pad/crop."""
    n_cmp = min(len(old_masks), len(new_masks))
    for idx in range(start_idx, n_cmp):
        oy, ox = np.where(old_masks[idx] > 0)
        ny, nx = np.where(new_masks[idx] > 0)
        if len(oy) == 0 or len(ny) == 0:
            continue
        if (
            (int(oy.max()) - int(oy.min()) == int(ny.max()) - int(ny.min()))
            and (int(ox.max()) - int(ox.min()) == int(nx.max()) - int(nx.min()))
        ):
            return int(nx.min()) - int(ox.min()), int(ny.min()) - int(oy.min())
    for idx in range(min(start_idx, n_cmp) - 1, -1, -1):
        om = old_masks[idx] > 0
        nm = new_masks[idx] > 0
        oy, ox = np.where(om)
        ny, nx = np.where(nm)
        if len(oy) == 0 or len(ny) == 0:
            continue
        oy0, oy1 = int(oy.min()), int(oy.max())
        ny0, ny1 = int(ny.min()), int(ny.max())
        if (oy1 - oy0 == ny1 - ny0) and (int(ox.max()) - int(ox.min()) == int(nx.max()) - int(nx.min())):
            return int(nx.min()) - int(ox.min()), ny0 - oy0
        dy = ny0 - oy0
        top_h = max(1, (oy1 - oy0 + 1) // 2)
        _, ox_top = np.where(om[oy0:oy0 + top_h, :])
        _, nx_top = np.where(nm[ny0:ny0 + top_h, :])
        if len(ox_top) > 0 and len(nx_top) > 0:
            return int(nx_top.min()) - int(ox_top.min()), dy
    return 0, 0


def _has_open_top_eyelet_hole(base_mask: np.ndarray, upper_fg: np.ndarray, ppm: float) -> bool:
    """Return True when L00 already carries an unobstructed, peel-safe circular hanging hole in its upper zone."""
    ys_b, _ = np.where(base_mask)
    if len(ys_b) == 0:
        return False
    y0_b = int(ys_b.min())
    bh_b = max(1, int(ys_b.max()) - y0_b + 1)
    top_limit_y = float(y0_b) + max(18.0 * float(ppm), 0.35 * float(bh_b))
    filled_base = binary_fill_holes(base_mask)
    holes_m = filled_base & (~base_mask)
    if not holes_m.any():
        return False
    n_cc, cc, st, cen = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=8)
    p2 = float(ppm) * float(ppm)
    k3 = np.ones((3, 3), dtype=np.uint8)
    for lbl in range(1, n_cc):
        area_mm2 = float(st[lbl, cv2.CC_STAT_AREA]) / max(p2, 1e-6)
        if not (5.0 <= area_mm2 <= 45.0):
            continue
        cy = float(cen[lbl, 1])
        if cy > top_limit_y:
            continue
        hm = cc == lbl
        if upper_fg.any() and bool((hm & upper_fg).any()):
            continue
        cnts, _ = cv2.findContours(hm.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        perim = float(cv2.arcLength(cnts[0], True))
        if perim <= 1e-3:
            continue
        circ = (4.0 * math.pi * float(st[lbl, cv2.CC_STAT_AREA])) / (perim * perim)
        if circ < 0.65:
            continue
        rim = (cv2.dilate(hm.astype(np.uint8), k3) > 0) & base_mask
        if rim.any():
            dist_no_hole = cv2.distanceTransform(
                np.pad((base_mask | hm).astype(np.uint8), 1, constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1]
            if (float(dist_no_hole[rim].min()) / float(ppm)) >= 1.0:
                return True
    return False


def _upper_silhouette_profile(mask: np.ndarray) -> np.ndarray:
    """Return per-column topmost foreground row (or H when empty) across a binary layer mask."""
    H = mask.shape[0]
    has_fg = mask.any(axis=0)
    return np.where(has_fg, np.argmax(mask, axis=0), H).astype(np.int32)


def _column_top_run_px(mask: np.ndarray, x: int, y0: int, max_px: int) -> int:
    """Return continuous vertical foreground run thickness in pixels downward from (x, y0), capped at max_px."""
    H = mask.shape[0]
    lim = min(H, int(y0) + max(1, int(max_px)))
    y = max(0, int(y0))
    while y < lim and bool(mask[y, x]):
        y += 1
    return y - max(0, int(y0))


def _select_unobstructed_crest_anchor(
    base_mask: np.ndarray,
    upper_fg: np.ndarray,
    ppm: float,
    r_out_px: float,
    neck_half_px: float,
) -> Tuple[int, int]:
    """Select the cleanest unobstructed (cx, y0_col) crest anchor on L00 inside the balanced [36%, 64%] zone."""
    H, W = base_mask.shape
    ys, xs = np.where(base_mask)
    x_min, x_max = int(xs.min()), int(xs.max())
    y_min, y_max = int(ys.min()), int(ys.max())
    sil_w = max(1, x_max - x_min + 1)
    bbox_h = max(1, y_max - y_min + 1)
    com_x = float(xs.mean())

    y_top = _upper_silhouette_profile(base_mask)
    y_up = _upper_silhouette_profile(upper_fg) if upper_fg.any() else np.full(W, H, dtype=np.int32)

    z0 = max(x_min, int(round(x_min + 0.36 * sil_w)))
    z1 = min(x_max, int(round(x_min + 0.64 * sil_w)))
    upper_lim = y_min + int(round(max(16.0 * ppm, 0.35 * bbox_h)))

    weld_half = max(1, int(round(1.6 * ppm)))      # 3.2 mm weld check (>= 3.0 mm solid tab base)
    neck_hi = max(1, int(round(neck_half_px)))
    ring_hi = max(2, int(round(r_out_px)))
    env_half = max(2, int(round(r_out_px + 1.0 * ppm)))
    run_cap_px = max(4, int(round(6.5 * ppm)))
    weld_tol_px = int(round(1.8 * ppm))

    cands = [x for x in range(z0, z1 + 1) if int(y_top[x]) <= upper_lim]
    if not cands:
        cands = [x for x in range(x_min, x_max + 1) if int(y_top[x]) <= upper_lim]
    if not cands:
        cx_fb = int(xs[int(np.argmin(np.abs(xs - com_x)))])
        y_fb = int(y_top[cx_fb])
        return cx_fb, (y_fb if y_fb < H else y_min)

    y_zone_min = min(int(y_top[x]) for x in cands)
    best_key: Optional[Tuple[float, float, float]] = None
    best_xy = (cands[0], int(y_top[cands[0]]))
    for x in cands:
        y0 = int(y_top[x])
        w_lo, w_hi = max(0, x - weld_half), min(W, x + weld_half + 1)
        n_lo, n_hi = max(0, x - neck_hi), min(W, x + neck_hi + 1)
        r_lo, r_hi = max(0, x - ring_hi), min(W, x + ring_hi + 1)
        e_lo, e_hi = max(0, x - env_half), min(W, x + env_half + 1)

        weld_ok_mm = float(np.sum(y_top[w_lo:w_hi] <= y0 + weld_tol_px)) / ppm
        base_drop_mm = max(0.0, float(int(y_top[w_lo:w_hi].max()) - y0) / ppm)
        shoulder_span_mm = float(int(y_top[n_lo:n_hi].max()) - int(y_top[n_lo:n_hi].min())) / ppm
        run_mm = float(_column_top_run_px(base_mask, x, y0, run_cap_px)) / ppm

        wall_l0_mm = max(0.0, float(y0 - int(y_top[e_lo:e_hi].min())) / ppm)
        wall_up_mm = max(0.0, float(y0 - int(y_up[e_lo:e_hi].min())) / ppm)
        ring_min_y = min(int(y_top[r_lo:r_hi].min()), int(y_up[r_lo:r_hi].min()))
        ring_wall_mm = max(0.0, float(y0 - ring_min_y) / ppm)

        below_apex_mm = max(0.0, float(y0 - y_zone_min) / ppm)
        dist_com_mm = abs(float(x) - com_x) / ppm

        p_weld = max(0.0, 3.0 - weld_ok_mm) * 8.0 + max(0.0, base_drop_mm - 1.2) * 3.0
        p_thin = max(0.0, 3.5 - run_mm) * 2.5
        p_slope = max(0.0, shoulder_span_mm - 1.6) * 1.8
        p_wall = (
            max(0.0, wall_l0_mm - 0.8) * 3.0
            + max(0.0, wall_up_mm - 0.8) * 3.5
            + max(0.0, ring_wall_mm - 0.5) * 4.0
        )
        score = 1.0 * below_apex_mm + 0.55 * dist_com_mm + p_weld + p_thin + p_slope + p_wall
        key = (round(score, 6), round(dist_com_mm, 4), round(below_apex_mm, 4))
        if best_key is None or key < best_key:
            best_key = key
            best_xy = (x, y0)
    return best_xy


def clear_eyelet_bore_on_upper_layers(
    masks: Sequence[np.ndarray],
    cx: float,
    cy: float,
    r_hole_px: float,
    ppm: float,
    r_out_px: Optional[float] = None,
) -> List[np.ndarray]:
    """Clear upper-layer (L01+) material only when it physically extends into the circular eyelet bore."""
    if len(masks) <= 1:
        return [(m > 0).copy() for m in masks]

    ppm_f = max(float(ppm), 1e-6)
    H, W = masks[0].shape
    r_out = float(r_out_px) if r_out_px is not None else (4.2 * ppm_f)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot(xx - float(cx), yy - float(cy))
    bore_core = dist <= float(r_hole_px)
    bore_clear = dist <= (float(r_hole_px) + 0.35 * ppm_f)
    ring_zone = dist <= (r_out + 1.0 * ppm_f)
    top_notch = (
        (np.abs(xx - float(cx)) <= (float(r_hole_px) + 0.45 * ppm_f))
        & (yy <= float(cy) + 0.25 * float(r_hole_px))
        & (dist <= r_out + 0.8 * ppm_f)
    )
    k3 = np.ones((3, 3), dtype=np.uint8)
    min_island_px = max(8, int(round(10.0 * ppm_f * ppm_f)))

    out: List[np.ndarray] = [(masks[0] > 0).copy()]
    for raw_m in masks[1:]:
        um = (raw_m > 0).copy()
        if not (um & bore_core).any():
            out.append(um)
            continue

        cleared = um & (~bore_clear)
        if cleared.any():
            # If clearing the bore left a paper-thin (<1.05 mm) loop wrapping the bore, open only its top crest
            holes_c = (binary_fill_holes(cleared) & (~cleared)) & bore_core
            if holes_c.any():
                filled_c = binary_fill_holes(cleared)
                dist_ext_mm = cv2.distanceTransform(
                    np.pad(filled_c.astype(np.uint8), 1, constant_values=0), cv2.DIST_L2, 5
                )[1:-1, 1:-1] / ppm_f
                bore_rim = (cv2.dilate(holes_c.astype(np.uint8), k3) > 0) & cleared
                if bore_rim.any() and float(dist_ext_mm[bore_rim].min()) < 1.05:
                    cleared = cleared & (~top_notch)

            # Drop any fragile detached micro-splinter created strictly inside the eyelet ring zone
            n_cc, cc, st, _ = cv2.connectedComponentsWithStats(cleared.astype(np.uint8), connectivity=8)
            if n_cc > 2:
                kept = np.zeros_like(cleared)
                for lbl in range(1, n_cc):
                    cm = cc == lbl
                    if bool((cm & (~ring_zone)).any()) or int(st[lbl, cv2.CC_STAT_AREA]) >= min_island_px:
                        kept |= cm
                if kept.any():
                    cleared = kept
        out.append(cleared)
    return out


def _is_cumulative_leadwork_top(
    masks: Sequence[np.ndarray],
    cx: int,
    y0_col: int,
    neck_half_px: float,
    ppm: float,
) -> bool:
    """Return True when masks forms a cumulative >=3-layer stained-glass/mandala stack whose L_top caps the outer rim at the eyelet crest."""
    if len(masks) < 3:
        return False
    top_m = masks[-1] > 0
    if not top_m.any():
        return False
    if int(cv2.connectedComponents(top_m.astype(np.uint8), connectivity=8)[0] - 1) != 1:
        return False
    for i in range(1, len(masks)):
        m_prev = masks[i - 1] > 0
        m_cur = masks[i] > 0
        a_prev = int(m_prev.sum())
        a_cur = int(m_cur.sum())
        if a_prev <= 0 or a_cur <= 0 or a_cur > int(round(a_prev * 1.03)):
            return False
        if float((m_cur & m_prev).sum()) / float(a_cur) < 0.90:
            return False

    filled_0 = binary_fill_holes(masks[0] > 0)
    filled_top = binary_fill_holes(top_m)
    if float((filled_top & filled_0).sum()) / float(max(1, int(filled_0.sum()))) < 0.80:
        return False
    top_holes = filled_top & (~top_m)
    if not top_holes.any():
        return False
    n_h, _, st_h, _ = cv2.connectedComponentsWithStats(top_holes.astype(np.uint8), connectivity=8)
    min_cell_px = max(4, int(round(1.5 * float(ppm) * float(ppm))))
    n_cells = sum(1 for lb in range(1, n_h) if int(st_h[lb, cv2.CC_STAT_AREA]) >= min_cell_px)
    if n_cells < 3:
        return False

    W = top_m.shape[1]
    x_nl = max(0, int(math.floor(cx - neck_half_px)))
    x_nr = min(W - 1, int(math.ceil(cx + neck_half_px)))
    yt_top = _upper_silhouette_profile(top_m)
    crest_lim = int(y0_col) + int(round(3.5 * float(ppm)))
    return float(np.mean(yt_top[x_nl : x_nr + 1] <= crest_lim)) >= 0.70


def weld_single_backplate_eyelet(
    masks: Sequence[np.ndarray],
    ppm: float,
    pen_draw_paths: Optional[Sequence[Dict[str, Any]]] = None,
    allow_expand: bool = True,
    tight_crop_top: bool = True,
    return_shift: bool = False,
    max_h_mm: Optional[float] = None,
    cumulative_aperture: Optional[bool] = None,
) -> Tuple[Any, ...]:
    """Synthesize a compact, unobstructed, filleted hanging eyelet on L00 (plus coaxial L_top cap on cumulative leadwork stacks)."""
    if not masks:
        empty_pens = [dict(p) for p in (pen_draw_paths or [])]
        return ([], empty_pens, (0.0, 0.0)) if return_shift else ([], empty_pens)

    H0, W0 = masks[0].shape
    hy0, hx0 = np.where(masks[0] > 0)
    if len(hy0) == 0:
        copy_m = [(m > 0).copy() for m in masks]
        copy_p = [dict(p) for p in (pen_draw_paths or [])]
        return (copy_m, copy_p, (0.0, 0.0)) if return_shift else (copy_m, copy_p)

    ppm_f = max(float(ppm), 1e-6)
    r_out_px = 4.2 * ppm_f       # 8.4 mm outer diameter
    r_hole_px = 1.6 * ppm_f      # 3.2 mm inner bore (8.04 mm^2 area, 2.6 mm solid wall)
    neck_half_px = 2.6 * ppm_f   # 5.2 mm solid base weld (>= 3.0 mm) strictly on L00
    margin_px = int(np.ceil(4.5 * ppm_f))
    shift_x = 0.0
    shift_y = 0.0

    out = [(m > 0).copy() for m in masks]
    shifted_pens: List[Dict[str, Any]] = []
    for p in (pen_draw_paths or []):
        pc = dict(p)
        if "polylines_px" in pc:
            pc["polylines_px"] = [[(float(px), float(py)) for px, py in poly] for poly in pc["polylines_px"]]
        if "polylines_mm" in pc:
            pc["polylines_mm"] = [[(float(mx), float(my)) for mx, my in poly] for poly in pc["polylines_mm"]]
        shifted_pens.append(pc)

    def _shift_all_pens(dx_px: float, dy_px: float) -> None:
        dx_mm, dy_mm = dx_px / ppm_f, dy_px / ppm_f
        for pc in shifted_pens:
            if "polylines_px" in pc:
                pc["polylines_px"] = [
                    [(px + dx_px, py + dy_px) for px, py in poly] for poly in pc["polylines_px"]
                ]
            if "polylines_mm" in pc:
                pc["polylines_mm"] = [
                    [(mx + dx_mm, my + dy_mm) for mx, my in poly] for poly in pc["polylines_mm"]
                ]

    upper_fg_0 = np.zeros((H0, W0), dtype=bool)
    for um in out[1:]:
        upper_fg_0 |= um
    if _has_open_top_eyelet_hole(out[0], upper_fg_0, ppm_f):
        return (out, shifted_pens, (0.0, 0.0)) if return_shift else (out, shifted_pens)

    if allow_expand:
        top_y0 = int(hy0.min())
        needed_top = int(round(12.0 * ppm_f))
        extra_top = max(0, needed_top - top_y0)
        if extra_top > 0:
            H_pad = H0 + extra_top
            padded = []
            for m in out:
                c = np.zeros((H_pad, W0), dtype=bool)
                c[extra_top : extra_top + H0, :] = m
                padded.append(c)
            out = padded
            shift_y += float(extra_top)
            _shift_all_pens(0.0, float(extra_top))

    H, W = out[0].shape
    base_mask = out[0]
    upper_fg = np.zeros((H, W), dtype=bool)
    for um in out[1:]:
        upper_fg |= um

    cx, y0_col = _select_unobstructed_crest_anchor(base_mask, upper_fg, ppm_f, r_out_px, neck_half_px)

    extra_left = 0
    extra_right = 0
    if allow_expand:
        extra_left = max(0, margin_px - cx)
        extra_right = max(0, (cx + margin_px) - (W - 1))
        if extra_left > 0 or extra_right > 0:
            W_pad = W + extra_left + extra_right
            padded = []
            for m in out:
                c = np.zeros((H, W_pad), dtype=bool)
                c[:, extra_left : extra_left + W] = m
                padded.append(c)
            out = padded
            shift_x += float(extra_left)
            cx += extra_left
            W = W_pad
            base_mask = out[0]
            upper_fg = np.zeros((H, W), dtype=bool)
            for um in out[1:]:
                upper_fg |= um
            _shift_all_pens(float(extra_left), 0.0)
    else:
        cx_clamped = max(margin_px, min(W - 1 - margin_px, cx))
        if cx_clamped != cx:
            cx = cx_clamped
            ys_c = np.where(base_mask[:, cx])[0]
            if len(ys_c) > 0:
                y0_col = int(ys_c.min())

    # Detect cumulative stained-glass/mandala stack where L_top forms the outer leadwork silhouette at the top crest
    if cumulative_aperture is False or len(out) < 3:
        cap_top_leadwork = False
    elif cumulative_aperture is True:
        top_probe = out[-1] > 0
        yt_probe = _upper_silhouette_profile(top_probe)
        x_pl = max(0, int(math.floor(cx - neck_half_px)))
        x_pr = min(W - 1, int(math.ceil(cx + neck_half_px)))
        cap_top_leadwork = bool(
            top_probe.any()
            and int(cv2.connectedComponents(top_probe.astype(np.uint8), connectivity=8)[0] - 1) == 1
            and float(np.mean(yt_probe[x_pl : x_pr + 1] <= int(y0_col) + int(round(3.5 * ppm_f)))) >= 0.70
        )
    else:
        cap_top_leadwork = _is_cumulative_leadwork_top(out, cx, y0_col, neck_half_px, ppm_f)

    # Base flush seating; lift +1.0..1.5 mm when L01+ overlaps the bore or upper collar while respecting JOY_XTRA_MAX_H_MM
    cy_base = y0_col - int(round(2.4 * ppm_f))
    cy = cy_base if allow_expand else max(margin_px, cy_base)

    union_pre = base_mask | upper_fg
    ys_pre = np.where(union_pre)[0]
    y_bot_all = int(ys_pre.max()) if len(ys_pre) > 0 else (H - 1)
    h_cap_mm = float(JOY_XTRA_MAX_H_MM)
    if max_h_mm is not None and float(max_h_mm) > 0.0:
        h_cap_mm = min(h_cap_mm, float(max_h_mm))
    cy_joy_floor = y_bot_all + 1 - int(math.floor(h_cap_mm * ppm_f)) + int(math.ceil(r_out_px))
    cy_hard_floor = min(cy, cy_joy_floor) if allow_expand else margin_px

    clearance_fg = np.zeros((H, W), dtype=bool)
    if cap_top_leadwork:
        for um in out[1:-1]:
            clearance_fg |= um
    else:
        clearance_fg = upper_fg

    if clearance_fg.any():
        r_bore_clear = r_hole_px + 0.45 * ppm_f
        r_roi = int(math.ceil(r_out_px)) + 1

        def _overlaps_region(cy_test: int, collar_below_mm: float) -> Tuple[bool, bool]:
            y_lo = max(0, cy_test - r_roi)
            y_hi = min(H, cy_test + r_roi + 1)
            x_lo = max(0, cx - r_roi)
            x_hi = min(W, cx + r_roi + 1)
            sub = clearance_fg[y_lo:y_hi, x_lo:x_hi]
            if not sub.any():
                return False, False
            sy_sub, sx_sub = np.mgrid[y_lo:y_hi, x_lo:x_hi]
            d2 = (sx_sub - cx) ** 2 + (sy_sub - cy_test) ** 2
            hit_bore = bool(((d2 <= r_bore_clear ** 2) & sub).any())
            hit_collar = bool(((d2 <= r_out_px ** 2) & (sy_sub <= cy_test + collar_below_mm * ppm_f) & sub).any())
            return hit_bore, hit_collar

        hit_b0, hit_c0 = _overlaps_region(cy, 2.8)
        if hit_b0 or (not cap_top_leadwork and hit_c0):
            min_lift_px = max(1, int(round(1.0 * ppm_f)))
            max_lift_px = max(min_lift_px, int(round(1.5 * ppm_f)))
            cy_lifted = cy
            for step in range(min_lift_px, max_lift_px + 1):
                cand_cy = max(cy_hard_floor, cy - step)
                cy_lifted = cand_cy
                hb, hc = _overlaps_region(cand_cy, 1.8)
                if not hb and (cap_top_leadwork or not hc):
                    break
            cy = cy_lifted

        # If L01+ still intrudes into the circular bore itself, nudge minimally upward (capped to prevent a tall stalk)
        max_bore_escape_cy = max(cy_hard_floor, cy_base - int(round(3.0 * ppm_f)))
        while cy > max_bore_escape_cy:
            hb, _ = _overlaps_region(cy, 1.8)
            if not hb:
                break
            cy -= 1

    if allow_expand and cy < margin_px:
        add_top = margin_px - cy
        H_pad = H + add_top
        padded = []
        for m in out:
            c = np.zeros((H_pad, W), dtype=bool)
            c[add_top : add_top + H, :] = m
            padded.append(c)
        out = padded
        shift_y += float(add_top)
        cy += add_top
        y0_col += add_top
        H = H_pad
        base_mask = out[0]
        _shift_all_pens(0.0, float(add_top))

    # Build >= 3.0 mm (5.2 mm) welded tab base following local L00 thickness without poking out thin undersides
    y_top_cur = _upper_silhouette_profile(base_mask)
    neck = np.zeros((H, W), dtype=bool)
    x_nl = max(0, int(math.floor(cx - neck_half_px)))
    x_nr = min(W - 1, int(math.ceil(cx + neck_half_px)))
    overlap_max_px = max(2, int(round(2.4 * ppm_f)))
    run_probe_px = overlap_max_px + int(round(2.0 * ppm_f))
    slope_cap_px = int(round(3.5 * ppm_f))
    max_neck_bot = y0_col
    for xc in range(x_nl, x_nr + 1):
        yt_c = int(y_top_cur[xc])
        if yt_c < H and yt_c <= y0_col + slope_cap_px:
            run_c = _column_top_run_px(base_mask, xc, yt_c, run_probe_px)
            ov_c = min(overlap_max_px, max(1, run_c - 1)) if run_c >= int(round(1.6 * ppm_f)) else max(1, run_c)
            yb_c = min(H - 1, yt_c + ov_c)
        else:
            yb_c = min(H - 1, y0_col + max(1, int(round(1.0 * ppm_f))))
        if yb_c >= cy:
            neck[max(0, int(cy)) : yb_c + 1, xc] = True
            if yb_c > max_neck_bot:
                max_neck_bot = yb_c

    yy, xx = np.mgrid[0:H, 0:W]
    dist = np.hypot(xx - cx, yy - cy)
    eyelet_solid = (dist <= r_out_px) | neck
    eyelet_hole = dist <= r_hole_px

    # Weld strictly onto L00 (backplate) with smooth concave filleted shoulders
    orig_0 = out[0]
    merged = orig_0 | eyelet_solid
    f_r = max(2, int(round(1.2 * ppm_f)))
    fy0 = max(0, int(cy))
    fy1 = min(H, int(max_neck_bot) + f_r + 2)
    fx0 = max(0, int(cx - r_out_px) - 2 * f_r - 2)
    fx1 = min(W, int(cx + r_out_px) + 2 * f_r + 2)
    if fy1 > fy0 and fx1 > fx0:
        k_fil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * f_r + 1, 2 * f_r + 1))
        roi_cl = cv2.morphologyEx(merged[fy0:fy1, fx0:fx1].astype(np.uint8), cv2.MORPH_CLOSE, k_fil) > 0
        merged[fy0:fy1, fx0:fx1] |= roi_cl

    max_pocket_px = int(round(20.0 * ppm_f * ppm_f))
    orig_holes = binary_fill_holes(orig_0) & (~orig_0)
    new_holes = (binary_fill_holes(merged) & (~merged)) & (~orig_holes)
    if new_holes.any():
        nh, cch, sth, _ = cv2.connectedComponentsWithStats(new_holes.astype(np.uint8), connectivity=8)
        for lbl in range(1, nh):
            if int(sth[lbl, cv2.CC_STAT_AREA]) <= max_pocket_px:
                merged |= (cch == lbl)
    out[0] = _keep_largest_cc(merged & (~eyelet_hole))

    # On cumulative stained-glass/mandala stacks, weld a coaxial top-leadwork collar ring on L_top strictly flush
    # atop L00's eyelet tab (same center, same >=3.2mm concentric bore, same >=1.0mm rim, zero downward stalks on L01..L_{top-1}).
    if cap_top_leadwork and len(out) >= 3:
        top_orig = out[-1]
        top_orig_holes = binary_fill_holes(top_orig) & (~top_orig)
        added_l0 = out[0] & (~orig_0)
        y_top_lead = _upper_silhouette_profile(top_orig)
        neck_top = np.zeros((H, W), dtype=bool)
        max_nt_bot = y0_col
        for xc in range(x_nl, x_nr + 1):
            yt_t = int(y_top_lead[xc])
            if yt_t < H and yt_t <= y0_col + slope_cap_px:
                run_t = _column_top_run_px(top_orig, xc, yt_t, run_probe_px)
                ov_t = min(overlap_max_px, max(1, run_t - 1)) if run_t >= int(round(1.6 * ppm_f)) else max(1, run_t)
                yb_t = min(H - 1, yt_t + ov_t)
            else:
                yb_t = min(H - 1, y0_col + max(1, int(round(1.0 * ppm_f))))
            if yb_t >= cy:
                neck_top[max(0, int(cy)) : yb_t + 1, xc] = True
                if yb_t > max_nt_bot:
                    max_nt_bot = yb_t
        merged_top = top_orig | added_l0 | (neck_top & out[0] & (~top_orig_holes))
        fy1_t = min(H, int(max_nt_bot) + f_r + 2)
        if fy1_t > fy0 and fx1 > fx0:
            k_fil_t = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * f_r + 1, 2 * f_r + 1))
            roi_t = cv2.morphologyEx(merged_top[fy0:fy1_t, fx0:fx1].astype(np.uint8), cv2.MORPH_CLOSE, k_fil_t) > 0
            merged_top[fy0:fy1_t, fx0:fx1] |= (
                roi_t & out[0][fy0:fy1_t, fx0:fx1] & (~top_orig_holes[fy0:fy1_t, fx0:fx1])
            )
        new_top_holes = (binary_fill_holes(merged_top) & (~merged_top)) & (~top_orig_holes) & (~eyelet_hole)
        if new_top_holes.any():
            nt_h, cc_th, st_th, _ = cv2.connectedComponentsWithStats(new_top_holes.astype(np.uint8), connectivity=8)
            for lbl in range(1, nt_h):
                if int(st_th[lbl, cv2.CC_STAT_AREA]) <= max_pocket_px:
                    merged_top |= (cc_th == lbl) & out[0] & (~top_orig_holes)
        cand_top = _keep_largest_cc(merged_top & (~eyelet_hole))
        if cand_top.any():
            out[-1] = cand_top

    # Guarantee L01+ never plugs or clips across the circular eyelet bore (zero-op when clear)
    out = clear_eyelet_bore_on_upper_layers(out, float(cx), float(cy), r_hole_px, ppm_f, r_out_px=r_out_px)

    if tight_crop_top:
        union_after = np.zeros((H, W), dtype=bool)
        for m in out:
            union_after |= m
        ys_a, xs_a = np.where(union_after)
        if len(ys_a) > 0:
            y_trim = int(ys_a.min())
            x_lo_trim = int(xs_a.min()) if (extra_left > 0 or extra_right > 0) else 0
            x_hi_trim = (int(xs_a.max()) + 1) if (extra_left > 0 or extra_right > 0) else W
            if y_trim > 0 or x_lo_trim > 0 or x_hi_trim < W:
                out = [m[y_trim:, x_lo_trim:x_hi_trim].copy() for m in out]
                shift_x -= float(x_lo_trim)
                shift_y -= float(y_trim)
                _shift_all_pens(-float(x_lo_trim), -float(y_trim))

    if return_shift:
        return out, shifted_pens, (float(shift_x), float(shift_y))
    return out, shifted_pens


def weld_eyelet(
    masks: List[np.ndarray],
    ppm: float,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    return_shift: bool = False,
    max_w_mm: Optional[float] = None,
    max_h_mm: Optional[float] = None,
    cumulative_aperture: Optional[bool] = None,
    colors: Optional[Sequence[str]] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    min_neck_mm: Optional[float] = None,
) -> Tuple[Any, ...]:
    """Expand canvas margin and weld a compact, unobstructed 8.4mm outer / 3.2mm inner eyelet on L00 (plus coaxial L_top cap on cumulative leadwork stacks)."""
    out, shifted_pens, (raw_dx, raw_dy) = weld_single_backplate_eyelet(
        masks,
        float(ppm),
        pen_draw_paths=pen_draw_paths,
        allow_expand=True,
        tight_crop_top=True,
        return_shift=True,
        max_h_mm=max_h_mm,
        cumulative_aperture=cumulative_aperture,
    )
    shift_dx_px = int(round(float(raw_dx)))
    shift_dy_px = int(round(float(raw_dy)))
    if not out:
        if return_shift:
            return out, shifted_pens, 0.0, 0.0, float(ppm), 0, 0
        return out, shifted_pens, 0.0, 0.0, float(ppm)
    H, W = out[0].shape
    ppm_eff, shifted_pens = clamp_diecut_bounds(
        W, H, max(float(ppm), 1e-6), shifted_pens, max_w_mm=max_w_mm, max_h_mm=max_h_mm
    )
    eff_neck_e = min_neck_mm
    if eff_neck_e is None and colors and _resolve_hex_finish(colors[-1], palette_finishes) == "glitter":
        eff_neck_e = float(GLITTER_MIN_PEEL_NECK_MM)
    if ppm_eff > float(ppm) + 1e-6:
        out, shifted_pens = _ensure_welded_banner_cuttable(
            out, shifted_pens, ppm_eff, force_check=False, min_neck_mm=eff_neck_e
        )
    new_w_mm = round(float(W) / ppm_eff, 2)
    new_h_mm = round(float(H) / ppm_eff, 2)
    if return_shift:
        return out, shifted_pens, new_w_mm, new_h_mm, ppm_eff, shift_dx_px, shift_dy_px
    return out, shifted_pens, new_w_mm, new_h_mm, ppm_eff


def _hex_cie_lightness(hex_color: str) -> float:
    """Compute CIE L* (0..100) lightness for a '#RRGGBB' sRGB hex color."""
    hx = str(hex_color or "").strip().lstrip("#")
    if len(hx) == 3:
        hx = "".join(c * 2 for c in hx)
    if len(hx) != 6:
        return 50.0
    try:
        r, g, b = (int(hx[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    except ValueError:
        return 50.0

    def _lin(c: float) -> float:
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    y = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
    return (116.0 * (y ** (1.0 / 3.0)) - 16.0) if y > 0.008856 else (903.3 * y)


def _shadowbox_aperture_window(
    H: int,
    W: int,
    pad_px: int,
    ppm: float,
    frame_shape: Optional[str],
) -> np.ndarray:
    """Compute the innermost MatFrame hollow aperture window (True = visible interior) without importing custom_frames_v2."""
    sh = str(frame_shape or "").strip().lower()
    ppm_f = max(float(ppm), 1e-6)
    if sh in ("", "none"):
        inset_px = max(4, int(pad_px) + int(round(4.0 * ppm_f)))
        ap = np.zeros((H, W), dtype=bool)
        if H > 2 * inset_px and W > 2 * inset_px:
            ap[inset_px:H - inset_px, inset_px:W - inset_px] = True
        else:
            ap[:, :] = True
        return ap

    in_w_mm = float(W - 2 * int(pad_px)) / ppm_f
    in_h_mm = float(H - 2 * int(pad_px)) / ppm_f
    min_dim = min(in_w_mm, in_h_mm)
    base_expand = 0.0
    if 105.0 <= min_dim < 150.0:
        if sh == "scalloped":
            base_expand = 3.6
        elif sh == "oval":
            base_expand = 1.8
        else:
            base_expand = 3.0

    ap = make_aperture_mask_v2(H, W, int(pad_px), ppm_f, shape=sh, expand_mm=base_expand)
    min_rail_px = min(
        max(int(pad_px) + max(3, int(round(0.8 * ppm_f))), int(round(5.8 * ppm_f))),
        max(4, min(H, W) // 4),
    )
    ap[:min_rail_px, :] = False
    ap[H - min_rail_px:, :] = False
    ap[:, :min_rail_px] = False
    ap[:, W - min_rail_px:] = False
    fm = ~ap
    n_cc, cc_m, st_m, _ = cv2.connectedComponentsWithStats(fm.astype(np.uint8), connectivity=8)
    if n_cc > 2:
        fm = cc_m == (1 + int(np.argmax(st_m[1:, cv2.CC_STAT_AREA])))
    return ~fm


def _split_greeting_lines(clean_text: str) -> List[List[str]]:
    """Return ordered single- and balanced two-line splits for cuttable shadowbox greeting plaques."""
    txt = " ".join(clean_text.strip().split())
    words = txt.split(" ")
    cands: List[List[str]] = []
    if len(words) >= 2:
        best_i = min(
            range(1, len(words)),
            key=lambda i: (
                max(len(" ".join(words[:i])), len(" ".join(words[i:]))),
                abs(len(" ".join(words[:i])) - len(" ".join(words[i:]))),
            ),
        )
        two_line = [" ".join(words[:best_i]), " ".join(words[best_i:])]
        three_line: Optional[List[str]] = None
        if len(words) >= 3 and max(len(ln) for ln in two_line) >= 11:
            bi, bj = min(
                ((i, j) for i in range(1, len(words) - 1) for j in range(i + 1, len(words))),
                key=lambda ij: (
                    max(
                        len(" ".join(words[:ij[0]])),
                        len(" ".join(words[ij[0]:ij[1]])),
                        len(" ".join(words[ij[1]:])),
                    ),
                    max(
                        len(" ".join(words[:ij[0]])),
                        len(" ".join(words[ij[0]:ij[1]])),
                        len(" ".join(words[ij[1]:])),
                    )
                    - min(
                        len(" ".join(words[:ij[0]])),
                        len(" ".join(words[ij[0]:ij[1]])),
                        len(" ".join(words[ij[1]:])),
                    ),
                ),
            )
            cand_3 = [
                " ".join(words[:bi]),
                " ".join(words[bi:bj]),
                " ".join(words[bj:]),
            ]
            if max(len(ln) for ln in cand_3) < max(len(ln) for ln in two_line):
                three_line = cand_3
        if len(txt) > 9:
            if three_line is not None and max(len(ln) for ln in two_line) >= 14:
                cands.append(three_line)
                cands.append(two_line)
            else:
                cands.append(two_line)
                if three_line is not None:
                    cands.append(three_line)
            if len(txt) <= 16:
                cands.append([txt])
        else:
            cands.append([txt])
            cands.append(two_line)
    else:
        cands.append([txt])
        if len(txt) > 10:
            half = len(txt) // 2
            cands.append([txt[:half], txt[half:]])
    return cands


def _render_tracked_cuttable_lines(
    lines: Sequence[str],
    font_px: int,
    ppm: float,
    *,
    track_mm: float = 1.35,
    gap_mm: float = 2.4,
    stencil_mode: bool = True,
    font_style: str = "auto",
    paper_finish: str = "matte",
    prompt: str = "",
    mode: str = "",
    frame_shape: str = "",
    max_w_px: Optional[int] = None,
) -> Optional[np.ndarray]:
    """Render tracked cut-out letters in the curated 6-family font catalog with stencil-safe webs."""
    ppm_f = max(float(ppm), 1e-6)
    joined_txt = " ".join(str(ln) for ln in lines)
    eff_font = normalize_font_style_name(
        font_style, prompt=prompt, custom_text=joined_txt, mode=mode, frame_shape=frame_shape
    )
    font = _load_font_safe(
        eff_font, max(10, int(font_px)), prompt=prompt, custom_text=joined_txt, mode=mode, frame_shape=frame_shape
    )
    is_glitter = str(paper_finish or "").strip().lower() == "glitter"
    eff_floor = float(GLITTER_MIN_PEEL_NECK_MM) if is_glitter else 1.09
    tmp = Image.new("L", (2400, 500), 0)
    dt = ImageDraw.Draw(tmp)
    space_px = max(6, int(round(2.8 * ppm_f)))
    can_pad = max(18, int(math.ceil(3.2 * ppm_f)))
    dot_diam_mm = 2.15 if stencil_mode else 2.05
    dot_gap_mm = max(eff_floor + 0.03, 1.38 if is_glitter else 1.12) if stencil_mode else 0.70
    min_web_mm = max(eff_floor, 1.35 if is_glitter else 1.09) if stencil_mode else 0.70

    def _compose_lines(cur_track_mm: float) -> Optional[np.ndarray]:
        track_px = max(2, int(math.ceil(max(float(cur_track_mm), min_web_mm) * ppm_f)))
        line_imgs: List[np.ndarray] = []
        for txt in lines:
            is_all_caps = txt == txt.upper()
            if (not stencil_mode) and eff_font == "script_bold" and (not is_all_caps) and ('"' not in txt):
                # Render cursive script words cleanly while thickening thin ligatures & separating apostrophes / '!' / '?'
                body = txt.rstrip("!?")
                tail = txt[len(body):]
                lbb = dt.textbbox((0, 0), txt, font=font)
                lh = max(12, lbb[3] - lbb[1] + 16)
                y_off_s = 8 - lbb[1]
                script_min_stroke = 1.42 if is_glitter else 1.18
                seg_tokens = [tok for tok in re.split(r"([ '])", body) if tok != ""]
                s_parts: List[Optional[np.ndarray]] = []
                for stok in seg_tokens:
                    if stok == " ":
                        s_parts.append(None)
                        continue
                    sb = dt.textbbox((0, 0), stok, font=font)
                    sw = max(4, sb[2] - sb[0] + 12)
                    ims = Image.new("L", (sw, lh), 0)
                    ImageDraw.Draw(ims).text((6 - sb[0], y_off_s), stok, fill=255, font=font)
                    arr_tok = np.array(ims) > 127
                    arr_tok = _thicken_hairline_glyph_strokes(
                        arr_tok,
                        ppm_f,
                        min_stroke_mm=script_min_stroke,
                    )
                    if stok == "'" and arr_tok.any():
                        k_ap = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                        arr_tok = cv2.dilate(arr_tok.astype(np.uint8), k_ap) > 0
                    elif arr_tok.any():
                        h_tok0 = _count_real_interior_holes(arr_tok, ppm_f, min_hole_mm2=0.85)
                        reinf_tok = reinforce_glyph_pinches(arr_tok, ppm_f, min_neck_mm=script_min_stroke)
                        if _count_real_interior_holes(reinf_tok, ppm_f, min_hole_mm2=0.85) >= h_tok0:
                            arr_tok = reinf_tok
                    _, xs_tok = np.where(arr_tok)
                    if len(xs_tok) > 0:
                        s_parts.append(arr_tok[:, int(xs_tok.min()):int(xs_tok.max()) + 1])
                for tch in tail:
                    cb = dt.textbbox((0, 0), tch, font=font)
                    cw = max(2, cb[2] - cb[0] + 8)
                    imt = Image.new("L", (cw, lh), 0)
                    ImageDraw.Draw(imt).text((4 - cb[0], y_off_s), tch, fill=255, font=font)
                    arr_t = _ensure_punctuation_dot_separation(np.array(imt) > 127, tch, ppm_f)
                    arr_t = _thicken_hairline_glyph_strokes(arr_t, ppm_f, min_stroke_mm=script_min_stroke)
                    _, xs_t = np.where(arr_t)
                    if len(xs_t) > 0:
                        s_parts.append(arr_t[:, int(xs_t.min()):int(xs_t.max()) + 1])
                if not any(p is not None for p in s_parts):
                    return None
                rc_h_s = max([lh] + [p.shape[0] for p in s_parts if p is not None])
                tw_s = sum((space_px if p is None else p.shape[1]) for p in s_parts) + track_px * max(0, len(s_parts) - 1)
                arr_s = np.zeros((rc_h_s, tw_s + 16), dtype=bool)
                x_s = 8
                for p in s_parts:
                    if p is None:
                        x_s += space_px + track_px
                    else:
                        arr_s[:p.shape[0], x_s:x_s + p.shape[1]] |= p
                        x_s += p.shape[1] + track_px
                ys_s, xs_s = np.where(arr_s)
                if len(ys_s) == 0:
                    return None
                line_imgs.append(arr_s[int(ys_s.min()):int(ys_s.max()) + 1, int(xs_s.min()):int(xs_s.max()) + 1])
                continue
            lbb = dt.textbbox((0, 0), txt, font=font)
            if max_w_px is not None:
                n_non_sp = sum(1 for ch_t in txt if ch_t != " ") + txt.count('"')
                n_sp = txt.count(" ")
                min_est_w = (lbb[2] - lbb[0]) + max(0, n_non_sp - 1) * max(0, track_px - 2) + n_sp * max(0, space_px - 4)
                if min_est_w > int(max_w_px) + 24:
                    return None
            lh = max(12, lbb[3] - lbb[1] + 12)
            y_off = 6 - lbb[1]
            cimgs: List[Optional[np.ndarray]] = []
            tick_stroke_mm = (1.38 if is_glitter else 1.14) if not stencil_mode else (0.85 if is_glitter else 0.70)
            for ch in txt:
                if ch == " ":
                    cimgs.append(None)
                    continue
                cb = dt.textbbox((0, 0), ch, font=font)
                cw = max(2, cb[2] - cb[0] + 8)
                im = Image.new("L", (cw, lh), 0)
                ImageDraw.Draw(im).text((4 - cb[0], y_off), ch, fill=255, font=font)
                arr = np.array(im) > 127
                if ch == '"':
                    cimgs.extend(_split_double_quote_ticks(arr, ppm_f, min_stroke_mm=tick_stroke_mm))
                    continue
                if ch in ("!", "?"):
                    arr = _ensure_punctuation_dot_separation(
                        arr,
                        ch,
                        ppm_f,
                        min_gap_mm=((1.46 if is_glitter else 1.15) if stencil_mode else 0.72),
                    )
                elif ch not in ("i", "j", ":", ";", ".", ","):
                    arr = _thicken_hairline_glyph_strokes(
                        arr,
                        ppm_f,
                        min_stroke_mm=((1.38 if is_glitter else 1.14) if not stencil_mode else (0.85 if is_glitter else 0.55)),
                    )
                _, xs_c = np.where(arr)
                if len(xs_c) > 0:
                    cimgs.append(arr[:, int(xs_c.min()):int(xs_c.max()) + 1])
            if not any(c is not None for c in cimgs):
                return None
            rc_h = max([lh] + [c.shape[0] for c in cimgs if c is not None])
            tw_row = (
                sum((space_px if c is None else c.shape[1]) for c in cimgs)
                + track_px * max(0, len(cimgs) - 1)
            )
            rc = np.zeros((rc_h, tw_row + 16), dtype=bool)
            x = 8
            for c in cimgs:
                if c is None:
                    x += space_px + track_px
                else:
                    rc[:c.shape[0], x:x + c.shape[1]] |= c
                    x += c.shape[1] + track_px
            ys_r, xs_r = np.where(rc)
            if len(ys_r) == 0:
                return None
            line_imgs.append(rc[int(ys_r.min()):int(ys_r.max()) + 1, int(xs_r.min()):int(xs_r.max()) + 1])

        max_w = max(a.shape[1] for a in line_imgs)
        if max_w_px is not None and max_w > int(max_w_px):
            return None
        gap_px = max(4, int(round(float(gap_mm) * ppm_f)))
        tot_h = sum(a.shape[0] for a in line_imgs) + gap_px * max(0, len(line_imgs) - 1)
        out = np.zeros((tot_h + 2 * can_pad, max_w + 2 * can_pad), dtype=bool)
        y = can_pad
        for a in line_imgs:
            x = can_pad + (max_w - a.shape[1]) // 2
            out[y:y + a.shape[0], x:x + a.shape[1]] = a
            y += a.shape[0] + gap_px
        return _fill_subkerf_aa_holes(
            out,
            ppm_f,
            max_speck_mm2=(0.62 if (eff_font == "script_bold" and stencil_mode) else 0.25),
        )

    can = _compose_lines(float(track_mm))
    if can is None:
        return None

    # Positive paper letters (stencil_mode=False) benefit from 1px bold dilation + pinch reinforcement.
    # Negative stencil cutouts (stencil_mode=True) MUST NOT dilate cutouts (that erodes webs and plugs R/A/B/O counters!).
    is_cursive_script_app = (
        (not stencil_mode)
        and eff_font == "script_bold"
        and any(ln != ln.upper() and ('"' not in ln) for ln in lines)
    )
    h0 = _count_real_interior_holes(can, ppm_f, min_hole_mm2=(0.45 if is_cursive_script_app else 1.0))
    if (not stencil_mode) and (not is_cursive_script_app):
        n0 = int(cv2.connectedComponents(can.astype(np.uint8), connectivity=8)[0] - 1)
        k_bold = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        bold = cv2.dilate(can.astype(np.uint8), k_bold) > 0
        if (
            int(cv2.connectedComponents(bold.astype(np.uint8), connectivity=8)[0] - 1) == n0
            and _count_real_interior_holes(bold, ppm_f, min_hole_mm2=1.0) == h0
            and _min_inter_cc_gap_mm(bold, ppm_f) >= min_web_mm
        ):
            can = bold
        else:
            bold_done = False
            wider = _compose_lines(float(track_mm) + 0.35)
            if wider is not None:
                nw0 = int(cv2.connectedComponents(wider.astype(np.uint8), connectivity=8)[0] - 1)
                hw0 = _count_real_interior_holes(wider, ppm_f, min_hole_mm2=1.0)
                bold_w = cv2.dilate(wider.astype(np.uint8), k_bold) > 0
                if (
                    nw0 == n0
                    and int(cv2.connectedComponents(bold_w.astype(np.uint8), connectivity=8)[0] - 1) == nw0
                    and _count_real_interior_holes(bold_w, ppm_f, min_hole_mm2=1.0) == hw0
                    and _min_inter_cc_gap_mm(bold_w, ppm_f) >= min_web_mm
                ):
                    can = bold_w
                    bold_done = True
            if not bold_done:
                H_can, W_can = can.shape[:2]
                n_g, cc_g, st_g, _ = cv2.connectedComponentsWithStats(can.astype(np.uint8), connectivity=8)
                safe_gap_mm = dot_gap_mm + (0.60 / ppm_f)
                r_win_b = max(4, int(math.ceil(safe_gap_mm * ppm_f)) + 3)
                for lbl in range(1, n_g):
                    bx0 = int(st_g[lbl, cv2.CC_STAT_LEFT])
                    by0 = int(st_g[lbl, cv2.CC_STAT_TOP])
                    bw_c = int(st_g[lbl, cv2.CC_STAT_WIDTH])
                    bh_c = int(st_g[lbl, cv2.CC_STAT_HEIGHT])
                    wy0, wy1 = max(0, by0 - r_win_b), min(H_can, by0 + bh_c + r_win_b)
                    wx0, wx1 = max(0, bx0 - r_win_b), min(W_can, bx0 + bw_c + r_win_b)
                    comp_sub = cc_g[wy0:wy1, wx0:wx1] == lbl
                    other_sub = can[wy0:wy1, wx0:wx1] & (~comp_sub)
                    dil_sub = cv2.dilate(comp_sub.astype(np.uint8), k_bold) > 0
                    if other_sub.any():
                        inv_oth = np.ascontiguousarray(~other_sub, dtype=np.uint8)
                        d_other_mm = cv2.distanceTransform(inv_oth, cv2.DIST_L2, cv2.DIST_MASK_PRECISE) / ppm_f
                        if float(d_other_mm[dil_sub].min()) < safe_gap_mm:
                            continue
                    cand_b = can.copy()
                    cand_b[wy0:wy1, wx0:wx1] = other_sub | dil_sub
                    if (
                        int(cv2.connectedComponents(cand_b.astype(np.uint8), connectivity=8)[0] - 1) == n0
                        and _count_real_interior_holes(cand_b, ppm_f, min_hole_mm2=1.0) == h0
                    ):
                        can = cand_b

    # Enforce crisp punctuation dot apertures and minimum inter-aperture paper webs
    can = _upsize_punctuation_dots(
        can,
        ppm_f,
        target_diam_mm=dot_diam_mm,
        min_gap_mm=dot_gap_mm,
        min_non_dot_area_mm2=(3.55 if stencil_mode else (2.25 if is_glitter else 0.0)),
    )
    if stencil_mode:
        can = _enforce_min_aperture_gaps(can, ppm_f, min_gap_mm=dot_gap_mm)
        _, raw_c_area0, _ = measure_raw_counter_holes(can, ppm_f)
        if not validate_cuttable_glyph_mask(
            can, ppm_f, min_neck_mm=0.78, min_max_w_mm=1.30, min_area_mm2=7.0, min_comp_area_mm2=1.05
        ):
            reinf = reinforce_glyph_pinches(can, ppm_f, min_neck_mm=0.84)
            n_rh, raw_c_area1, _ = measure_raw_counter_holes(reinf, ppm_f)
            if (
                _count_real_interior_holes(reinf, ppm_f, min_hole_mm2=1.0) == h0
                and _min_inter_cc_gap_mm(reinf, ppm_f) >= min_web_mm
                and (raw_c_area0 <= 0.0 or (n_rh > 0 and raw_c_area1 >= 0.85 * raw_c_area0))
            ):
                can = reinf
    else:
        min_h_keep = 0.45 if is_cursive_script_app else 1.0
        _, raw_c_area0, _ = measure_raw_counter_holes(can, ppm_f)
        reinf_min = max(1.14, eff_floor)
        reinf = reinforce_glyph_pinches(can, ppm_f, min_neck_mm=reinf_min)
        n_rh, raw_c_area1, _ = measure_raw_counter_holes(reinf, ppm_f)
        if (
            _count_real_interior_holes(reinf, ppm_f, min_hole_mm2=min_h_keep) == h0
            and (raw_c_area0 <= 0.0 or (n_rh > 0 and raw_c_area1 >= max(0.45 if is_cursive_script_app else 1.15, 0.72 * raw_c_area0)))
        ):
            can = reinf
    can = _upsize_punctuation_dots(
        can,
        ppm_f,
        target_diam_mm=dot_diam_mm,
        min_gap_mm=dot_gap_mm,
        min_non_dot_area_mm2=(3.55 if stencil_mode else (2.25 if is_glitter else 0.0)),
    )
    if stencil_mode:
        can = _enforce_min_aperture_gaps(can, ppm_f, min_gap_mm=dot_gap_mm)
    can = _fill_subkerf_aa_holes(
        can,
        ppm_f,
        max_speck_mm2=(0.62 if (eff_font == "script_bold" and stencil_mode) else 0.25),
    )
    ys_f, xs_f = np.where(can)
    if len(ys_f) == 0:
        return None
    return can[int(ys_f.min()):int(ys_f.max()) + 1, int(xs_f.min()):int(xs_f.max()) + 1]


def _glyph_crop_meets_applique_floors(
    crop: np.ndarray,
    ppm: float,
    *,
    min_neck_mm: float = 1.25,
    min_piece_area_mm2: float = 6.5,
    min_piece_w_mm: float = 1.85,
    min_layer_max_w_mm: float = 2.05,
    require_harden_survival: bool = True,
) -> bool:
    """Verify glyphs meet Gate #10 peel necks, typographic punctuation dot floors, and harden_stack survival."""
    ppm_f = max(float(ppm), 1e-6)
    if not validate_cuttable_glyph_mask(crop, ppm_f, min_neck_mm=float(min_neck_mm), min_comp_area_mm2=1.15):
        return False
    n_cc, cc_lab, st, _ = cv2.connectedComponentsWithStats(crop.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return False
    p2 = ppm_f * ppm_f
    k_diam = max(3, int(round(1.48 * ppm_f)) | 1)
    k_hard = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_diam, k_diam))
    r_audit_px = 0.50 * ppm_f
    er_thresh_a = max(1.5, r_audit_px - (0.15 if ppm_f <= 6.0 else 0.0)) if ppm_f < 10.0 else (r_audit_px + 0.5)
    overall_max_w = 0.0
    n_main_glyphs = 0
    for lbl in range(1, n_cc):
        area_mm2 = float(st[lbl, cv2.CC_STAT_AREA]) / p2
        bw_mm = float(st[lbl, cv2.CC_STAT_WIDTH]) / ppm_f
        bh_mm = float(st[lbl, cv2.CC_STAT_HEIGHT]) / ppm_f
        min_dim_mm = min(bw_mm, bh_mm)
        max_dim_mm = max(bw_mm, bh_mm)
        cm = (cc_lab == lbl).astype(np.uint8)
        dist_cm = cv2.distanceTransform(
            np.pad(cm, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
        )[1:-1, 1:-1]
        w_mm_c = 2.0 * float(dist_cm.max()) / ppm_f

        # Separate compact typographic punctuation marks (! ? i j : ; ' " , = % dots/bars) from general 6.5 mm^2 appliqué floor
        is_typographic_punct = (
            area_mm2 < float(min_piece_area_mm2)
            and area_mm2 >= 2.0
            and min_dim_mm >= 1.45
            and w_mm_c >= 1.45
            and max_dim_mm <= 6.5
        )
        eff_min_area = 2.0 if is_typographic_punct else float(min_piece_area_mm2)
        eff_min_w = (
            1.45
            if (is_typographic_punct or not require_harden_survival)
            else float(min_piece_w_mm)
        )

        if area_mm2 < eff_min_area:
            return False
        if w_mm_c < eff_min_w:
            return False
        if not is_typographic_punct:
            n_main_glyphs += 1

        if require_harden_survival:
            # Mirror peel_integrity_hardener.py's exact audit_1mm + k_check survival gates so harden_stack keeps 100% of glyphs intact
            er_a = (dist_cm >= er_thresh_a).astype(np.uint8)
            if not er_a.any() or int(cv2.connectedComponents(er_a, connectivity=8)[0]) != 2:
                return False
            er_c = cv2.erode(cm, k_hard)
            if not er_c.any() or int(cv2.connectedComponents(er_c, connectivity=8)[0]) != 2:
                return False
            op_c = cv2.morphologyEx(cm, cv2.MORPH_OPEN, k_hard)
            if not op_c.any() or int(cv2.connectedComponents(op_c, connectivity=8)[0]) != 2:
                return False
            if float(op_c.sum()) / p2 < eff_min_area:
                return False
        if w_mm_c > overall_max_w:
            overall_max_w = w_mm_c
    return overall_max_w >= float(min_layer_max_w_mm) and (n_main_glyphs >= 1 or (n_cc - 1) >= 4)


def _ring_to_safe_cubic_d_pt(
    ring_mm: Sequence[Tuple[float, float]],
    *,
    is_hole: bool = False,
    min_seg_mm: float = 0.38,
    corner_deg: float = 42.0,
) -> str:
    """Emit a zero-overshoot opposite-winding cubic Bezier SVG subpath (pt) with clamped local handles."""
    raw = [(float(p[0]), float(p[1])) for p in ring_mm]
    if len(raw) >= 2 and math.hypot(raw[0][0] - raw[-1][0], raw[0][1] - raw[-1][1]) < 1e-6:
        raw = raw[:-1]
    if len(raw) < 3:
        return ""
    eff_min_seg = min(float(min_seg_mm), 0.36) if is_hole else float(min_seg_mm)

    # Curvature-preserving short-edge collapse: always eliminate the shortest edge < eff_min_seg
    # by removing whichever endpoint causes less perpendicular chord deviation (never chopping off corner apices!).
    pts: List[Tuple[float, float]] = list(raw)
    while len(pts) > 3:
        m = len(pts)
        min_l = float("inf")
        min_i = -1
        for i in range(m):
            j = (i + 1) % m
            l_ij = math.hypot(pts[j][0] - pts[i][0], pts[j][1] - pts[i][1])
            if l_ij < min_l:
                min_l = l_ij
                min_i = i
        if min_l >= eff_min_seg or min_i < 0:
            break
        ia = min_i
        ib = (min_i + 1) % m

        def _perp_err(idx_rm: int) -> float:
            p_pr = pts[(idx_rm - 1) % m]
            p_cu = pts[idx_rm]
            p_nx = pts[(idx_rm + 1) % m]
            vx, vy = p_nx[0] - p_pr[0], p_nx[1] - p_pr[1]
            vl = math.hypot(vx, vy)
            if vl < 1e-6:
                return math.hypot(p_cu[0] - p_pr[0], p_cu[1] - p_pr[1])
            return abs((p_cu[0] - p_pr[0]) * vy - (p_cu[1] - p_pr[1]) * vx) / vl

        if _perp_err(ia) <= _perp_err(ib):
            pts.pop(ia)
        else:
            pts.pop(ib)
    if len(pts) < 3:
        return ""
    # Apply strictly local corner relief ONLY at genuine <36 deg acute V-crotches so serifs/terminals stay crisp
    chamfered: List[Tuple[float, float]] = []
    m_c = len(pts)
    skip_next = False
    for i in range(m_c):
        if skip_next:
            skip_next = False
            continue
        p_pr, p_cu, p_nx = pts[(i - 1) % m_c], pts[i], pts[(i + 1) % m_c]
        v1 = (p_pr[0] - p_cu[0], p_pr[1] - p_cu[1])
        v2 = (p_nx[0] - p_cu[0], p_nx[1] - p_cu[1])
        l1, l2 = math.hypot(*v1), math.hypot(*v2)
        if l1 >= 0.30 and l2 >= 0.30:
            cos_in = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
            int_deg = math.degrees(math.acos(cos_in))
            # Also catch narrow 0.35-0.75 mm rounded tips whose 2-hop chord forms an acute <36 deg spike (prevents hardener snipping)
            if int_deg >= 38.0 and m_c >= 5 and max(l1, l2) < 0.85:
                p_pr2, p_nx2 = pts[(i - 2) % m_c], pts[(i + 2) % m_c]
                wv1 = (p_pr2[0] - p_cu[0], p_pr2[1] - p_cu[1])
                wv2 = (p_nx2[0] - p_cu[0], p_nx2[1] - p_cu[1])
                wl1, wl2 = math.hypot(*wv1), math.hypot(*wv2)
                if wl1 >= 0.60 and wl2 >= 0.60:
                    w_deg = math.degrees(math.acos(max(-1.0, min(1.0, (wv1[0] * wv2[0] + wv1[1] * wv2[1]) / (wl1 * wl2)))))
                    if w_deg < 36.0 and math.hypot(p_nx[0] - p_pr[0], p_nx[1] - p_pr[1]) >= 0.30:
                        continue
            if int_deg < 38.0:
                sin_half = max(0.08, math.sin(0.5 * math.radians(max(int_deg, 10.0))))
                req_step = 0.31 / (2.0 * sin_half)
                c_step = min(max(0.20, req_step), 0.78, 0.65 * l1, 0.65 * l2)
                if c_step >= 0.14:
                    q1 = (p_cu[0] + c_step * (v1[0] / l1), p_cu[1] + c_step * (v1[1] / l1))
                    q2 = (p_cu[0] + c_step * (v2[0] / l2), p_cu[1] + c_step * (v2[1] / l2))
                    rem1 = l1 - c_step
                    rem2 = l2 - c_step
                    if math.hypot(q2[0] - q1[0], q2[1] - q1[1]) >= 0.30 and (rem1 >= 0.28 or rem1 < 1e-4) and (rem2 >= 0.28 or rem2 < 1e-4):
                        chamfered.append(q1)
                        chamfered.append(q2)
                        continue
                # Asymmetric or near-apex V-crotch: pull back along longer leg directly to short-leg end (including ring seam i==0 / i==m_c-1)
                if l1 >= 0.50 and l2 < 0.85:
                    next_anchor = chamfered[0] if ((i + 1) == m_c and chamfered) else p_nx
                    s1 = min(0.85, max(0.38, l2 * 1.25), 0.78 * l1)
                    q1 = (p_cu[0] + s1 * (v1[0] / l1), p_cu[1] + s1 * (v1[1] / l1))
                    if math.hypot(next_anchor[0] - q1[0], next_anchor[1] - q1[1]) >= 0.30 and (l1 - s1) >= 0.28:
                        chamfered.append(q1)
                        continue
                if l2 >= 0.50 and l1 < 0.85:
                    prev_anchor = chamfered[-1] if chamfered else p_pr
                    s2 = min(0.85, max(0.38, l1 * 1.25), 0.78 * l2)
                    q2 = (p_cu[0] + s2 * (v2[0] / l2), p_cu[1] + s2 * (v2[1] / l2))
                    if math.hypot(q2[0] - prev_anchor[0], q2[1] - prev_anchor[1]) >= 0.30 and (l2 - s2) >= 0.28:
                        chamfered.append(q2)
                        continue
                # Fallback for tight <38 deg acute V-needle on short legs: drop needle tip p_cu when chord >= 0.30 mm
                ch_len = math.hypot(p_nx[0] - p_pr[0], p_nx[1] - p_pr[1])
                if ch_len >= 0.30:
                    perp_d = abs((p_cu[0] - p_pr[0]) * (p_nx[1] - p_pr[1]) - (p_cu[1] - p_pr[1]) * (p_nx[0] - p_pr[0])) / ch_len
                    if perp_d <= 0.45 or max(l1, l2) < 0.90:
                        continue
        chamfered.append(p_cu)
    pts = chamfered
    n0 = len(pts)
    area2 = sum(
        pts[i][0] * pts[(i + 1) % n0][1] - pts[(i + 1) % n0][0] * pts[i][1]
        for i in range(n0)
    )
    if (not is_hole and area2 < 0.0) or (is_hole and area2 > 0.0):
        pts = list(reversed(pts))

    # Classify corners on original polygon BEFORE subdividing long straight edges:
    # endpoints of long straight edges (>= 1.6 mm) turning >= 28 deg are true corners so stems NEVER bow laterally!
    orig_lens = [
        math.hypot(pts[(i + 1) % n0][0] - pts[i][0], pts[(i + 1) % n0][1] - pts[i][1])
        for i in range(n0)
    ]
    orig_corner: List[bool] = []
    for i in range(n0):
        p_prev, p_cur, p_next = pts[(i - 1) % n0], pts[i], pts[(i + 1) % n0]
        l1 = orig_lens[(i - 1) % n0]
        l2 = orig_lens[i]
        if l1 < 1e-6 or l2 < 1e-6:
            orig_corner.append(True)
            continue
        u1 = ((p_cur[0] - p_prev[0]) / l1, (p_cur[1] - p_prev[1]) / l1)
        u2 = ((p_next[0] - p_cur[0]) / l2, (p_next[1] - p_cur[1]) / l2)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, u1[0] * u2[0] + u1[1] * u2[1]))))
        # Mark true corners so long stems (>=1.6mm) never bow laterally AND short tight bends never form R<0.35mm drag-blade loops
        tight_bend_r = min(l1, l2) < 0.85 * math.sin(0.5 * math.radians(ang)) if ang > 28.0 else False
        if ang > float(corner_deg) or (max(l1, l2) >= 1.6 and ang >= 28.0) or tight_bend_r or (min(l1, l2) < 0.85 and ang >= 26.0):
            orig_corner.append(True)
        else:
            orig_corner.append(False)

    # Subdivide any long straight edge (> 1.4 mm) attached to a non-corner endpoint so straight stems stay strictly flat
    # while emitting minimal commands (anchor <= 1.2 mm from smooth end(s), keeping middle straight span as one flat segment)
    sub_pts: List[Tuple[float, float]] = []
    sub_corner: List[bool] = []
    for i in range(n0):
        j = (i + 1) % n0
        p0, p1 = pts[i], pts[j]
        sub_pts.append(p0)
        sub_corner.append(orig_corner[i])
        L = orig_lens[i]
        if L > 1.4 and not (orig_corner[i] and orig_corner[j]):
            dx, dy = (p1[0] - p0[0]) / L, (p1[1] - p0[1]) / L
            if L <= 2.6:
                sub_pts.append((0.5 * (p0[0] + p1[0]), 0.5 * (p0[1] + p1[1])))
                sub_corner.append(False)
            else:
                step = min(1.2, 0.35 * L)
                if not orig_corner[i]:
                    sub_pts.append((p0[0] + step * dx, p0[1] + step * dy))
                    sub_corner.append(False)
                if not orig_corner[j]:
                    sub_pts.append((p1[0] - step * dx, p1[1] - step * dy))
                    sub_corner.append(False)

    pts = sub_pts
    is_corner = sub_corner
    n = len(pts)
    edge_lens = [
        math.hypot(pts[(i + 1) % n][0] - pts[i][0], pts[(i + 1) % n][1] - pts[i][1])
        for i in range(n)
    ]

    tans: List[Tuple[float, float]] = []
    for i in range(n):
        if is_corner[i]:
            tans.append((0.0, 0.0))
            continue
        p_prev, p_cur, p_next = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        l1, l2 = edge_lens[(i - 1) % n], edge_lens[i]
        if l1 < 1e-6 or l2 < 1e-6:
            tans.append((0.0, 0.0))
            is_corner[i] = True
            continue
        u1 = ((p_cur[0] - p_prev[0]) / l1, (p_cur[1] - p_prev[1]) / l1)
        u2 = ((p_next[0] - p_cur[0]) / l2, (p_next[1] - p_cur[1]) / l2)
        tx, ty = u1[0] + u2[0], u1[1] + u2[1]
        tl = math.hypot(tx, ty)
        tans.append((tx / tl, ty / tl) if tl > 1e-6 else u2)

    # Rotate start index onto a smooth (non-corner) vertex when available so plunge seam avoids sharp corners
    smooth_idxs = [i for i, ic in enumerate(is_corner) if not ic]
    if smooth_idxs:
        s0 = smooth_idxs[0]
        pts = pts[s0:] + pts[:s0]
        tans = tans[s0:] + tans[:s0]
        is_corner = is_corner[s0:] + is_corner[:s0]
        edge_lens = edge_lens[s0:] + edge_lens[:s0]

    cmds = [f"M {pts[0][0] * PT_PER_MM:.2f} {pts[0][1] * PT_PER_MM:.2f}"]
    for i in range(n):
        j = (i + 1) % n
        p0, p1 = pts[i], pts[j]
        ch = edge_lens[i]
        if ch < 1e-5:
            continue
        dx = p1[0] - p0[0]
        dy = p1[1] - p0[1]
        ux, uy = dx / ch, dy / ch

        if is_corner[i] and is_corner[j]:
            cmds.append(f"L {p1[0] * PT_PER_MM:.2f} {p1[1] * PT_PER_MM:.2f}")
            continue

        # Strictly axis-aligned straight stems (>= 1.2 mm) or collinear tangents emit crisp flat L segments (zero overshoot)
        t0_collinear = is_corner[i] or (abs(tans[i][0] * uy - tans[i][1] * ux) <= 0.025 and (tans[i][0] * ux + tans[i][1] * uy) > 0.99)
        t1_collinear = is_corner[j] or (abs(tans[j][0] * uy - tans[j][1] * ux) <= 0.025 and (tans[j][0] * ux + tans[j][1] * uy) > 0.99)
        is_axis_straight = ch >= 1.2 and (abs(dx) <= 0.025 * ch or abs(dy) <= 0.025 * ch)
        if (t0_collinear and t1_collinear) or is_axis_straight:
            cmds.append(f"L {p1[0] * PT_PER_MM:.2f} {p1[1] * PT_PER_MM:.2f}")
            continue

        l_prev_i = edge_lens[(i - 1) % n]
        l_next_j = edge_lens[j]
        h1 = min(0.26 * ch, 0.32 * min(l_prev_i, ch), 0.48)
        h2 = min(0.26 * ch, 0.32 * min(ch, l_next_j), 0.48)

        if is_corner[i] or (tans[i][0] * ux + tans[i][1] * uy) <= 0.25:
            c1 = (p0[0] + h1 * ux, p0[1] + h1 * uy)
        else:
            c1 = (p0[0] + h1 * tans[i][0], p0[1] + h1 * tans[i][1])
        if is_corner[j] or (tans[j][0] * ux + tans[j][1] * uy) <= 0.25:
            c2 = (p1[0] - h2 * ux, p1[1] - h2 * uy)
        else:
            c2 = (p1[0] - h2 * tans[j][0], p1[1] - h2 * tans[j][1])

        cmds.append(
            f"C {c1[0] * PT_PER_MM:.2f} {c1[1] * PT_PER_MM:.2f} "
            f"{c2[0] * PT_PER_MM:.2f} {c2[1] * PT_PER_MM:.2f} "
            f"{p1[0] * PT_PER_MM:.2f} {p1[1] * PT_PER_MM:.2f}"
        )
    cmds.append("Z")
    return " ".join(cmds)


_SVG_TOK_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def _count_cubic_outer_and_holes(d_str: str) -> Tuple[int, int]:
    """Count exact (n_outer, n_holes) closed rings in an SVG path d string via Shapely polygon nesting depth."""
    if not d_str or not d_str.strip():
        return 0, 0
    tokens = _SVG_TOK_RE.findall(d_str)
    rings: List[List[Tuple[float, float]]] = []
    cur_ring: List[Tuple[float, float]] = []
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    cmd = ""
    idx = 0
    nt = len(tokens)

    def _flush() -> None:
        nonlocal cur_ring
        if len(cur_ring) >= 3:
            rings.append(cur_ring)
        cur_ring = []

    while idx < nt:
        tok = tokens[idx]
        if len(tok) == 1 and tok.isalpha():
            cmd = tok
            idx += 1
            if cmd in ("Z", "z"):
                cx, cy = sx, sy
                _flush()
            continue
        if cmd in ("M", "m"):
            if cur_ring:
                _flush()
            x, y = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            cur_ring = [(cx, cy)]
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = float(tokens[idx]), float(tokens[idx + 1])
            idx += 2
            if cmd == "l":
                x += cx
                y += cy
            cx, cy = x, y
            cur_ring.append((cx, cy))
        elif cmd in ("H", "h"):
            x = float(tokens[idx])
            idx += 1
            cx = (cx + x) if cmd == "h" else x
            cur_ring.append((cx, cy))
        elif cmd in ("V", "v"):
            y = float(tokens[idx])
            idx += 1
            cy = (cy + y) if cmd == "v" else y
            cur_ring.append((cx, cy))
        elif cmd in ("C", "c"):
            x1, y1 = float(tokens[idx]), float(tokens[idx + 1])
            x2, y2 = float(tokens[idx + 2]), float(tokens[idx + 3])
            x3, y3 = float(tokens[idx + 4]), float(tokens[idx + 5])
            idx += 6
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x3 += cx
                y3 += cy
            x0, y0 = cx, cy
            for step in range(1, 9):
                t = step / 8.0
                u = 1.0 - t
                px = u * u * u * x0 + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * x3
                py = u * u * u * y0 + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * y3
                cur_ring.append((px, py))
            cx, cy = x3, y3
        else:
            idx += 1
    _flush()

    polys: List[Polygon] = []
    for r in rings:
        try:
            p = Polygon(r)
            if not p.is_valid:
                p = p.buffer(0)
            if p.geom_type == "MultiPolygon":
                parts = [g for g in p.geoms if g.geom_type == "Polygon" and not g.is_empty and g.area > 1e-4]
                if parts:
                    p = max(parts, key=lambda g: g.area)
            if p.geom_type == "Polygon" and not p.is_empty and p.area > 1e-4:
                polys.append(p)
        except Exception:
            continue
    if not polys:
        return 0, 0

    areas = [float(p.area) for p in polys]
    reps = [p.representative_point() for p in polys]
    n_outer = 0
    n_holes = 0
    for i, ai in enumerate(areas):
        depth = 0
        rp = reps[i]
        for j, aj in enumerate(areas):
            if j != i and aj > ai + 1e-6 and polys[j].contains(rp):
                depth += 1
        if depth % 2 == 0:
            n_outer += 1
        else:
            n_holes += 1
    return n_outer, n_holes


def _apply_local_acute_crotch_relief(
    poly: Polygon,
    *,
    max_angle_deg: float = 34.0,
    relief_mm: float = 0.16,
) -> Polygon:
    """Apply strictly local (<0.18 mm) corner relief ONLY at genuine <34 deg V-crotches, leaving serifs/bowls crisp."""
    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return poly
    coords = list(poly.exterior.coords)
    if len(coords) < 4:
        return poly
    pts = [(float(x), float(y)) for x, y in coords[:-1]]
    n = len(pts)
    out: List[Tuple[float, float]] = []
    changed = False
    eff_rel = min(0.17, max(0.05, float(relief_mm)))
    for i in range(n):
        p0, p1, p2 = pts[(i - 1) % n], pts[i], pts[(i + 1) % n]
        v1 = (p0[0] - p1[0], p0[1] - p1[1])
        v2 = (p2[0] - p1[0], p2[1] - p1[1])
        l1, l2 = math.hypot(*v1), math.hypot(*v2)
        if l1 >= 0.45 and l2 >= 0.45:
            cos_in = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)))
            ang = math.degrees(math.acos(cos_in))
            if ang < float(max_angle_deg):
                step = min(eff_rel, 0.35 * l1, 0.35 * l2)
                if step >= 0.08:
                    q1 = (p1[0] + step * (v1[0] / l1), p1[1] + step * (v1[1] / l1))
                    q2 = (p1[0] + step * (v2[0] / l2), p1[1] + step * (v2[1] / l2))
                    out.extend([q1, q2])
                    changed = True
                    continue
        out.append(p1)
    if changed and len(out) >= 3:
        try:
            fixed = Polygon(out).buffer(0)
            if not fixed.is_empty and fixed.geom_type == "Polygon" and fixed.area >= 0.80 * poly.area:
                poly = fixed
        except Exception:
            pass

    # Also relieve narrow macro V-crotches where 1..3 short (<0.45 mm) bevel edges bridge
    # two long (>=0.70 mm) edges intersecting at <max_angle_deg (e.g. Georgia Bold 'M' crotch).
    try:
        m_coords = list(poly.exterior.coords)[:-1]
        mn = len(m_coords)
        if mn >= 6:
            edge_lens = [
                math.hypot(m_coords[(k + 1) % mn][0] - m_coords[k][0], m_coords[(k + 1) % mn][1] - m_coords[k][1])
                for k in range(mn)
            ]
            new_pts = list(m_coords)
            m_changed = False
            for i in range(mn):
                if edge_lens[(i - 1) % mn] < 0.70:
                    continue
                for span in (1, 2, 3):
                    if all(edge_lens[(i + k) % mn] < 0.45 for k in range(span)) and edge_lens[(i + span) % mn] >= 0.70:
                        a0, a1 = m_coords[(i - 1) % mn], m_coords[i]
                        b0, b1 = m_coords[(i + span) % mn], m_coords[(i + span + 1) % mn]
                        va = (a0[0] - a1[0], a0[1] - a1[1])
                        vb = (b1[0] - b0[0], b1[1] - b0[1])
                        la, lb = math.hypot(*va), math.hypot(*vb)
                        if la > 1e-6 and lb > 1e-6:
                            ca = max(-1.0, min(1.0, (va[0] * vb[0] + va[1] * vb[1]) / (la * lb)))
                            ang_m = math.degrees(math.acos(ca))
                            if ang_m < float(max_angle_deg):
                                ux = 0.5 * (va[0] / la + vb[0] / lb)
                                uy = 0.5 * (va[1] / la + vb[1] / lb)
                                un = math.hypot(ux, uy)
                                if un > 1e-6:
                                    dx, dy = 0.25 * ux / un, 0.25 * uy / un
                                    for k in range(span + 1):
                                        idx_k = (i + k) % mn
                                        w_k = 0.55 if (k == 0 or k == span) else 1.0
                                        px, py = m_coords[idx_k]
                                        new_pts[idx_k] = (px + w_k * dx, py + w_k * dy)
                                    m_changed = True
                        break
            if m_changed:
                fixed_m = Polygon(new_pts).buffer(0)
                if not fixed_m.is_empty and fixed_m.geom_type == "Polygon" and fixed_m.area >= 0.80 * poly.area:
                    return fixed_m
    except Exception:
        pass
    return poly


def _vectorize_cut_letters_16ppm(
    mask_bool: np.ndarray,
    w_mm: float,
    h_mm: float,
    ppm: float,
    min_neck_mm: float = 1.06,
) -> Tuple[str, List[Any], np.ndarray]:
    """Convert a multi-piece cut-letter mask to zero-overshoot 16-ppm cubic Beziers preserving all dots & counter holes."""
    m = np.asarray(mask_bool, dtype=bool)
    if not m.any():
        return "", [], m.copy()
    ppm_f = max(float(ppm), 1e-6)
    p2 = ppm_f * ppm_f
    n_cc_src, _, st_src, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    min_h_mm2 = 0.45 if (n_cc_src - 1) > 1 else 1.15
    expected_outer = sum(
        1 for lbl in range(1, n_cc_src) if (float(st_src[lbl, cv2.CC_STAT_AREA]) / p2) >= 1.15
    )
    expected_holes = _count_real_interior_holes(m, ppm_f, min_hole_mm2=min_h_mm2)

    eff_ppm = 16.0
    H_src, W_src = m.shape[:2]
    ys_nz, xs_nz = np.nonzero(m)
    roi_pad_px = max(4, int(math.ceil(2.5 * ppm_f)))
    ry0 = max(0, int(ys_nz.min()) - roi_pad_px)
    ry1 = min(H_src, int(ys_nz.max()) + 1 + roi_pad_px)
    rx0 = max(0, int(xs_nz.min()) - roi_pad_px)
    rx1 = min(W_src, int(xs_nz.max()) + 1 + roi_pad_px)
    m_work = m[ry0:ry1, rx0:rx1]
    mm_per_px_x = float(w_mm) / float(max(1, W_src))
    mm_per_px_y = float(h_mm) / float(max(1, H_src))
    x_off_mm = float(rx0) * mm_per_px_x
    y_off_mm = float(ry0) * mm_per_px_y
    work_w_mm = float(rx1 - rx0) * mm_per_px_x
    work_h_mm = float(ry1 - ry0) * mm_per_px_y
    hi_w = max(8, int(round(work_w_mm * eff_ppm)))
    hi_h = max(8, int(round(work_h_mm * eff_ppm)))

    best_d = ""
    best_rings_mm: List[Dict[str, Any]] = []
    best_score = (-1, -1)
    for interp, sigma_mm in ((cv2.INTER_CUBIC, 0.10), (cv2.INTER_LINEAR, 0.07), (cv2.INTER_NEAREST, 0.05)):
        m_hi = cv2.resize(m_work.astype(np.float32), (hi_w, hi_h), interpolation=interp) >= 0.5
        raw_rings = _sdf_subpixel_rings_mm(m_hi, target_ppm=eff_ppm, smooth_sigma_mm=sigma_mm)
        if x_off_mm != 0.0 or y_off_mm != 0.0:
            rings = [
                (
                    [(x + x_off_mm, y + y_off_mm) for x, y in r_ext],
                    [[(x + x_off_mm, y + y_off_mm) for x, y in r_h] for r_h in r_holes],
                )
                for r_ext, r_holes in raw_rings
            ]
        else:
            rings = raw_rings
        hole_ds: List[str] = []
        outer_ds: List[str] = []
        cand_rings_mm: List[Dict[str, Any]] = []
        for ext, holes in rings:
            p_raw = Polygon(ext).buffer(0).simplify(0.05, preserve_topology=True)
            if p_raw.is_empty:
                continue
            ext_polys = (
                list(p_raw.geoms)
                if p_raw.geom_type == "MultiPolygon"
                else ([p_raw] if p_raw.geom_type == "Polygon" else [])
            )
            ext_polys = [ep for ep in ext_polys if not ep.is_empty and ep.area >= 1.15]
            if not ext_polys:
                continue
            ext_polys = [_apply_local_acute_crotch_relief(ep, max_angle_deg=38.0, relief_mm=0.16) for ep in ext_polys]
            primary_ext = max(ext_polys, key=lambda g: g.area)
            raw_h_polys: List[Polygon] = []
            for hr in holes:
                hp_raw = Polygon(hr).buffer(0).simplify(0.05, preserve_topology=True)
                if hp_raw.is_empty:
                    continue
                h_polys = (
                    list(hp_raw.geoms)
                    if hp_raw.geom_type == "MultiPolygon"
                    else ([hp_raw] if hp_raw.geom_type == "Polygon" else [])
                )
                for hp in h_polys:
                    if (
                        not hp.is_empty
                        and hp.area >= min_h_mm2
                        and hp.exterior.distance(primary_ext.exterior) >= 0.72
                    ):
                        raw_h_polys.append(hp)
            # Apply strictly local (<0.18 mm) relief ONLY at genuine <34 deg acute V-crotches
            # (never global R=0.42 mm melting, keeping serifs, terminals, and bowl curves razor-crisp!).
            # Also surgically reinforce ONLY sub-0.60 mm thin hairlines/serif tips via mitered top-hat dilation
            # so serif strokes avoid <0.45 mm drag-blade slit warnings while thick stems & webs remain untouched.
            safe_h_polys: List[Polygon] = []
            is_loose_vec = (n_cc_src - 1) > 1
            for h_idx, hp in enumerate(raw_h_polys):
                cur_hp = hp
                try:
                    core_hp = cur_hp.buffer(-0.30, join_style=3).buffer(0.30, join_style=3)
                    thin_parts = (
                        None
                        if (is_loose_vec or float(min_neck_mm) >= 1.25)
                        else cur_hp.difference(core_hp)
                    )
                except Exception:
                    thin_parts = None
                if thin_parts is not None and not thin_parts.is_empty and thin_parts.area > 0.02:
                    try:
                        # Grow ONLY thin (<0.60 mm) serif/hairline parts within safe clearance zone (>=1.18mm rim, >=1.14mm sibling webs).
                        # Try whole-letter widening first; if pinched bay serifs fail, selectively widen interior strokes (area >= 0.45 mm²).
                        grow_env = primary_ext.buffer(-1.18)
                        for o_idx, other in enumerate(raw_h_polys):
                            if o_idx != h_idx:
                                grow_env = grow_env.difference(other.buffer(1.14))
                        def _neg_metrics(hole_g: Polygon) -> Tuple[int, float]:
                            neg_g = primary_ext.difference(hole_g)
                            er_n = neg_g.buffer(-0.53)
                            n_cc = 0 if er_n.is_empty else (len(list(er_n.geoms)) if er_n.geom_type == "MultiPolygon" else 1)
                            er23 = neg_g.buffer(-0.23, join_style=1)
                            n23 = 0 if er23.is_empty else (len(list(er23.geoms)) if er23.geom_type == "MultiPolygon" else 1)
                            return n_cc, float(n23)
                        base_neg_cc, base_n23 = _neg_metrics(cur_hp)
                        grown_thin = thin_parts.buffer(0.16, join_style=2, mitre_limit=2.5).intersection(grow_env)
                        w_hp = cur_hp.union(grown_thin).buffer(0).simplify(0.04, preserve_topology=True)
                        whole_ok = (
                            not w_hp.is_empty
                            and w_hp.geom_type == "Polygon"
                            and w_hp.area >= min_h_mm2
                            and w_hp.exterior.distance(primary_ext.exterior) >= 1.12
                            and all(
                                w_hp.distance(other) >= 1.12
                                for o_idx, other in enumerate(raw_h_polys)
                                if o_idx != h_idx
                            )
                            and _neg_metrics(w_hp)[0] <= base_neg_cc
                        )
                        if whole_ok:
                            cur_hp = w_hp
                        else:
                            tp_geoms = (
                                list(thin_parts.geoms)
                                if hasattr(thin_parts, "geoms")
                                else [thin_parts]
                            )
                            tp_geoms = sorted(
                                [g for g in tp_geoms if not g.is_empty and g.area >= 0.45],
                                key=lambda g: g.area,
                                reverse=True,
                            )
                            for part in tp_geoms:
                                accepted_part = False
                                for buf_step in (0.16, 0.09):
                                    grown_part = part.buffer(buf_step, join_style=2, mitre_limit=2.5).intersection(grow_env)
                                    if grown_part.is_empty:
                                        continue
                                    c_hp = cur_hp.union(grown_part).buffer(0).simplify(0.04, preserve_topology=True)
                                    if (
                                        not c_hp.is_empty
                                        and c_hp.geom_type == "Polygon"
                                        and c_hp.area >= min_h_mm2
                                        and c_hp.exterior.distance(primary_ext.exterior) >= 1.12
                                        and all(
                                            c_hp.distance(other) >= 1.12
                                            for o_idx, other in enumerate(raw_h_polys)
                                            if o_idx != h_idx
                                        )
                                    ):
                                        cand_cc, cand_n23 = _neg_metrics(c_hp)
                                        if cand_cc <= base_neg_cc and cand_n23 <= base_n23:
                                            cur_hp = c_hp
                                            base_neg_cc, base_n23 = cand_cc, cand_n23
                                            accepted_part = True
                                            break
                                if not accepted_part and float(part.area) >= 0.45:
                                    # Still widen ultra-thin (<0.50 mm) horizontal serif bars by +0.09 mm if interior bay stays >= 0.42 mm
                                    grown_min = part.buffer(0.09, join_style=2, mitre_limit=2.5).intersection(grow_env)
                                    if not grown_min.is_empty:
                                        c_min = cur_hp.union(grown_min).buffer(0).simplify(0.04, preserve_topology=True)
                                        if (
                                            not c_min.is_empty
                                            and c_min.geom_type == "Polygon"
                                            and len(c_min.interiors) == len(cur_hp.interiors)
                                            and c_min.exterior.distance(primary_ext.exterior) >= 1.12
                                            and all(c_min.distance(other) >= 1.12 for o_idx, other in enumerate(raw_h_polys) if o_idx != h_idx)
                                            and _neg_metrics(c_min)[0] <= base_neg_cc
                                            and not primary_ext.difference(c_min).buffer(-0.21, join_style=1).is_empty
                                        ):
                                            er21 = primary_ext.difference(c_min).buffer(-0.21, join_style=1)
                                            er21_b = primary_ext.difference(cur_hp).buffer(-0.21, join_style=1)
                                            n21 = 0 if er21.is_empty else (len(list(er21.geoms)) if er21.geom_type == "MultiPolygon" else 1)
                                            n21_b = 0 if er21_b.is_empty else (len(list(er21_b.geoms)) if er21_b.geom_type == "MultiPolygon" else 1)
                                            if n21 <= n21_b:
                                                cur_hp = c_min
                                                base_neg_cc, base_n23 = _neg_metrics(cur_hp)
                            # If any <0.66 mm serif arm/neck still splits under -0.33 mm drag-blade opening (e.g. storybook_display 'M'/'E'),
                            # gently thicken those thin parts (+0.10 / +0.07 mm) within matte >=1.07 mm peel clearance so drag-blade hardening
                            # cannot pinch off sub-1.0 mm² serif confetti or <0.45 mm narrow slits.
                            try:
                                def _split_stats(poly_g: Polygon) -> Tuple[int, int]:
                                    er33 = poly_g.buffer(-0.33, join_style=1)
                                    if er33.is_empty:
                                        return (0, 0)
                                    geoms33 = list(er33.geoms) if er33.geom_type == "MultiPolygon" else [er33]
                                    small33 = sum(1 for gg in geoms33 if float(gg.area) < 1.25)
                                    return (len(geoms33), small33)
                                er26_chk = cur_hp.buffer(-0.26, join_style=1)
                                n26_chk = 0 if er26_chk.is_empty else (len(list(er26_chk.geoms)) if er26_chk.geom_type == "MultiPolygon" else 1)
                                n33_b, sm33_b = _split_stats(cur_hp)
                                if n26_chk != 1 or sm33_b > 0:
                                    cur_ext_d = float(cur_hp.exterior.distance(primary_ext.exterior))
                                    cur_oth_d = min(
                                        (float(cur_hp.distance(other)) for o_idx, other in enumerate(raw_h_polys) if o_idx != h_idx),
                                        default=99.0,
                                    )
                                    req_ext_m = max(1.06, min(1.08, cur_ext_d - 0.005))
                                    req_oth_m = min(1.07, max(0.95, cur_oth_d - 0.005))
                                    grow_env_m = primary_ext.buffer(-(req_ext_m + 0.01))
                                    for o_idx, other in enumerate(raw_h_polys):
                                        if o_idx != h_idx:
                                            grow_env_m = grow_env_m.difference(other.buffer(req_oth_m + 0.01))
                                    tp_all = sorted(
                                        [g for g in (list(thin_parts.geoms) if hasattr(thin_parts, "geoms") else [thin_parts]) if not g.is_empty and g.area >= 0.14],
                                        key=lambda g: g.area,
                                        reverse=True,
                                    )
                                    for part in tp_all:
                                        for step_s in (0.10, 0.07):
                                            grown_s = part.buffer(step_s, join_style=2, mitre_limit=2.5).intersection(grow_env_m)
                                            if grown_s.is_empty:
                                                continue
                                            c_s = cur_hp.union(grown_s).buffer(0).simplify(0.04, preserve_topology=True)
                                            if (
                                                not c_s.is_empty
                                                and c_s.geom_type == "Polygon"
                                                and len(c_s.interiors) == len(cur_hp.interiors)
                                                and c_s.exterior.distance(primary_ext.exterior) >= req_ext_m
                                                and all(c_s.distance(other) >= req_oth_m for o_idx, other in enumerate(raw_h_polys) if o_idx != h_idx)
                                                and _neg_metrics(c_s)[0] <= base_neg_cc
                                            ):
                                                n33_s, sm33_s = _split_stats(c_s)
                                                if (n33_s == 1 and sm33_s == 0) or (sm33_s < sm33_b) or (sm33_s == sm33_b and n33_s < n33_b):
                                                    er21_s = primary_ext.difference(c_s).buffer(-0.21, join_style=1)
                                                    er21_b = primary_ext.difference(cur_hp).buffer(-0.21, join_style=1)
                                                    n21_s = 0 if er21_s.is_empty else (len(list(er21_s.geoms)) if er21_s.geom_type == "MultiPolygon" else 1)
                                                    n21_b = 0 if er21_b.is_empty else (len(list(er21_b.geoms)) if er21_b.geom_type == "MultiPolygon" else 1)
                                                    if n21_s <= n21_b:
                                                        cur_hp = c_s
                                                        n33_b, sm33_b = n33_s, sm33_s
                                                        base_neg_cc, base_n23 = _neg_metrics(cur_hp)
                                                        break
                            except Exception:
                                pass
                    except Exception:
                        pass
                if not is_loose_vec and float(min_neck_mm) < 1.25:
                    try:
                        # Smoothly fillet <0.56 mm concave letter V-pockets (e.g. Georgia Bold 'M'/'A' stem-diagonal pockets)
                        # via round morphological closing while preserving existing >=1.35 mm glitter or >=1.12 mm matte clearances.
                        cur_ext_cl = float(cur_hp.exterior.distance(primary_ext.exterior))
                        cur_oth_cl = min(
                            (float(cur_hp.distance(other)) for o_idx, other in enumerate(raw_h_polys) if o_idx != h_idx),
                            default=99.0,
                        )
                        req_ext_cl = max(1.12, min(1.42, cur_ext_cl - 0.02))
                        req_oth_cl = max(1.12, min(1.42, cur_oth_cl - 0.02))
                        er_r = 0.68 if cur_oth_cl >= 1.32 else 0.53
                        grow_env_p = primary_ext.buffer(-(req_ext_cl + 0.02))
                        for o_idx, other in enumerate(raw_h_polys):
                            if o_idx != h_idx:
                                grow_env_p = grow_env_p.difference(other.buffer(req_oth_cl + 0.02))
                        closed_hp = cur_hp.buffer(0.28, resolution=6, join_style=1).buffer(-0.28, resolution=6, join_style=1)
                        pockets = closed_hp.difference(cur_hp).intersection(grow_env_p)
                        if not pockets.is_empty and 0.005 < pockets.area <= 1.40:
                            p_hp = cur_hp.union(pockets).buffer(0).simplify(0.03, preserve_topology=True)
                            neg_p = primary_ext.difference(p_hp)
                            neg_b = primary_ext.difference(cur_hp)
                            er_p = neg_p.buffer(-er_r)
                            er_b = neg_b.buffer(-er_r)
                            n_p = 0 if er_p.is_empty else (len(list(er_p.geoms)) if er_p.geom_type == "MultiPolygon" else 1)
                            n_b = 0 if er_b.is_empty else (len(list(er_b.geoms)) if er_b.geom_type == "MultiPolygon" else 1)
                            # Never shrink any cardstock island/lobe below 1.25 mm² (or smaller than cur_hp's min island)
                            def _min_neg_a(ng: Any) -> float:
                                gs = list(ng.geoms) if hasattr(ng, "geoms") else [ng]
                                return min((float(g.area) for g in gs if g.area > 0.01), default=99.0)
                            if (
                                not p_hp.is_empty
                                and p_hp.geom_type == "Polygon"
                                and len(p_hp.interiors) == len(cur_hp.interiors)
                                and p_hp.area >= min_h_mm2
                                and p_hp.exterior.distance(primary_ext.exterior) >= req_ext_cl
                                and all(
                                    p_hp.distance(other) >= req_oth_cl
                                    for o_idx, other in enumerate(raw_h_polys)
                                    if o_idx != h_idx
                                )
                                and n_p <= n_b
                                and _min_neg_a(neg_p) >= min(1.25, _min_neg_a(neg_b))
                            ):
                                cur_hp = p_hp
                    except Exception:
                        pass
                is_tight_loop = is_loose_vec and cur_hp.area < 4.5 and cur_hp.buffer(-0.37).is_empty
                is_med_small_loop = (not is_tight_loop) and is_loose_vec and 1.65 <= cur_hp.area < 2.2 and cur_hp.buffer(-0.51).is_empty
                needs_loop_relief = is_tight_loop or is_med_small_loop
                if needs_loop_relief:
                    # Widen/smooth small loose-letter counter holes (<0.37 mm or <0.51 mm & 1.65..2.2 mm², e.g. SignPainter 'A')
                    # using coarse resolution=4 + simplify(0.08) so drag-blade hardening keeps area >=1.0 mm² and r >=0.35 mm.
                    try:
                        cur_ext_d = float(cur_hp.exterior.distance(primary_ext.exterior))
                        if is_tight_loop:
                            smooth_hp = cur_hp.buffer(0.38, resolution=4).buffer(-0.35, resolution=4).simplify(0.08, preserve_topology=True)
                            min_r_check = 0.36
                            min_ext_d = max(0.76, min(0.85, 0.88 * cur_ext_d))
                            min_other_d = 0.75
                        else:
                            smooth_hp = cur_hp.buffer(0.38, resolution=4).buffer(-0.31, resolution=4).simplify(0.08, preserve_topology=True)
                            min_r_check = 0.48
                            min_ext_d = max(0.74, min(0.85, 0.85 * cur_ext_d))
                            min_other_d = 0.75
                        if (
                            not smooth_hp.is_empty
                            and smooth_hp.geom_type == "Polygon"
                            and smooth_hp.area >= max(min_h_mm2, cur_hp.area)
                            and not smooth_hp.buffer(-min_r_check).is_empty
                            and smooth_hp.exterior.distance(primary_ext.exterior) >= min_ext_d
                            and all(
                                smooth_hp.distance(other) >= min_other_d
                                for o_idx, other in enumerate(raw_h_polys)
                                if o_idx != h_idx
                            )
                        ):
                            cur_hp = smooth_hp
                    except Exception:
                        pass
                rel_hp = (
                    cur_hp
                    if (needs_loop_relief or (is_loose_vec and cur_hp.area < 4.5))
                    else _apply_local_acute_crotch_relief(cur_hp, max_angle_deg=38.0, relief_mm=0.16)
                )
                if not is_loose_vec and not rel_hp.is_empty and rel_hp.geom_type == "Polygon":
                    # Widen <1.10 mm pinched negative-space cardstock bay mouths (e.g. retro_rounded bulbous 'E'/'&' bars)
                    # by shaving <=0.38 mm strictly at the pinch mouth so 1.00 mm (or 1.35 mm glitter) peel opening stays 1-CC.
                    try:
                        is_glit_vec = float(min_neck_mm) >= 1.34
                        probe_radii = (0.58, 0.63, 0.68, 0.72) if is_glit_vec else (0.46, 0.49, 0.52, 0.55)
                        step_radii = (0.10, 0.18, 0.26, 0.34, 0.42, 0.48) if is_glit_vec else (0.08, 0.14, 0.20, 0.26, 0.32, 0.38)
                        for r_chk in probe_radii:
                            neg_chk = primary_ext.difference(rel_hp)
                            er_chk = neg_chk.buffer(-r_chk, quad_segs=4)
                            er_parts = [
                                g for g in (er_chk.geoms if er_chk.geom_type == "MultiPolygon" else [er_chk])
                                if not g.is_empty
                            ]
                            if len(er_parts) <= 1:
                                continue
                            op_chk = unary_union(er_parts).buffer(r_chk, quad_segs=4)
                            op_lobes = [
                                g for g in (op_chk.geoms if op_chk.geom_type == "MultiPolygon" else [op_chk])
                                if not g.is_empty
                            ]
                            diff_chk = neg_chk.difference(op_chk)
                            d_parts = [
                                g for g in (diff_chk.geoms if hasattr(diff_chk, "geoms") else [diff_chk])
                                if isinstance(g, Polygon) and not g.is_empty and g.area >= 0.002
                            ]
                            pinch_segs = [
                                g for g in d_parts
                                if sum(1 for lb in op_lobes if g.buffer(0.10, quad_segs=3).intersects(lb)) >= 2
                            ]
                            if not pinch_segs:
                                continue
                            for step_mm in step_radii:
                                add_g = unary_union([sg.buffer(step_mm, quad_segs=4) for sg in pinch_segs])
                                c_hp = rel_hp.difference(add_g).buffer(0).simplify(0.03, preserve_topology=True)
                                if (
                                    c_hp.is_empty
                                    or c_hp.geom_type != "Polygon"
                                    or len(c_hp.interiors) != len(rel_hp.interiors)
                                    or c_hp.area < max(min_h_mm2, 0.78 * rel_hp.area)
                                    or c_hp.buffer(-0.22).is_empty
                                ):
                                    continue
                                ok_all = True
                                neg_cand = primary_ext.difference(c_hp)
                                for rr in probe_radii:
                                    er_rr = neg_cand.buffer(-rr, quad_segs=4)
                                    n_rr = sum(
                                        1 for g in (er_rr.geoms if er_rr.geom_type == "MultiPolygon" else [er_rr])
                                        if not g.is_empty
                                    )
                                    if n_rr > 1:
                                        ok_all = False
                                        break
                                if ok_all:
                                    rel_hp = c_hp
                                    break
                    except Exception:
                        pass
                if (
                    not rel_hp.is_empty
                    and rel_hp.geom_type == "Polygon"
                    and rel_hp.area >= min_h_mm2
                    and rel_hp.exterior.distance(primary_ext.exterior) >= 0.72
                    and all(
                        rel_hp.distance(other) >= 0.65
                        for o_idx, other in enumerate(raw_h_polys)
                        if o_idx != h_idx
                    )
                ):
                    safe_h_polys.append(rel_hp)
                else:
                    safe_h_polys.append(cur_hp)
            hole_coords_mm: List[List[Tuple[float, float]]] = []
            for hp in safe_h_polys:
                h_pts = list(hp.exterior.coords)
                d_h = _ring_to_safe_cubic_d_pt(h_pts, is_hole=True)
                if d_h:
                    hole_ds.append(d_h)
                    hole_coords_mm.append([(float(x), float(y)) for x, y in h_pts])
            for ep in ext_polys:
                e_pts = list(ep.exterior.coords)
                d_o = _ring_to_safe_cubic_d_pt(e_pts, is_hole=False)
                if d_o:
                    outer_ds.append(d_o)
                    cand_rings_mm.append({
                        "exterior": [(float(x), float(y)) for x, y in e_pts],
                        "holes": hole_coords_mm if ep is primary_ext else [],
                    })
        if not outer_ds:
            continue
        cand_d = " ".join(hole_ds + outer_ds)
        sc = (
            1 if len(outer_ds) == expected_outer else 0,
            min(len(hole_ds), expected_holes) - abs(len(outer_ds) - expected_outer),
        )
        if sc > best_score:
            best_score = sc
            best_d = cand_d
            best_rings_mm = cand_rings_mm
        if len(outer_ds) == expected_outer and len(hole_ds) >= expected_holes:
            return cand_d, cand_rings_mm, m.copy()
    return best_d, best_rings_mm, m.copy()


def _hex_cie_lab(hex_color: str) -> Tuple[float, float, float]:
    """Compute CIE L*a*b* (D65) for a '#RRGGBB' sRGB hex color."""
    hx = str(hex_color or "").strip().lstrip("#")
    if len(hx) == 3:
        hx = "".join(c * 2 for c in hx)
    if len(hx) != 6:
        return (50.0, 0.0, 0.0)
    try:
        rgb = np.array([[[int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)]]], dtype=np.float32) / 255.0
    except ValueError:
        return (50.0, 0.0, 0.0)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2Lab)[0, 0]
    return (float(lab[0]), float(lab[1]), float(lab[2]))


def _hex_delta_e(hex_a: str, hex_b: str) -> float:
    """Compute CIE76 Delta-E between two '#RRGGBB' swatches."""
    la, aa, ba = _hex_cie_lab(hex_a)
    lb, ab, bb = _hex_cie_lab(hex_b)
    return float(math.sqrt((la - lb) ** 2 + (aa - ab) ** 2 + (ba - bb) ** 2))


def _choose_stencil_plaque_colors(
    colors: Sequence[str],
    custom_palette: Optional[Sequence[str]] = None,
    *,
    default_dark: str = "#28374E",
    default_light: str = "#F6F1E3",
    palette_locked: bool = False,
) -> Tuple[str, str]:
    """Choose high-contrast (dark_bg_hex, light_fg_hex) for 1-piece inverted stencil plaques."""
    safe_pal = _safe_palette_hexes(custom_palette)
    if palette_locked:
        locked_pool = safe_pal if safe_pal else _safe_palette_hexes(colors)
        if len(locked_pool) >= 2:
            best_pair: Optional[Tuple[int, int, float, float, str, str]] = None
            for i in range(len(locked_pool)):
                for j in range(i + 1, len(locked_pool)):
                    a, b = locked_pool[i], locked_pool[j]
                    la, lb = _hex_cie_lightness(a), _hex_cie_lightness(b)
                    dark_h, light_h = (a, b) if la <= lb else (b, a)
                    dl = abs(lb - la)
                    de = _hex_delta_e(dark_h, light_h)
                    key = (
                        1 if dl >= 35.0 else 0,
                        1 if dl >= 22.0 else 0,
                        round(dl, 2),
                        round(de, 2),
                        dark_h,
                        light_h,
                    )
                    if best_pair is None or key > best_pair:
                        best_pair = key
            if best_pair is not None:
                return best_pair[4], best_pair[5]
        if len(locked_pool) == 1:
            return locked_pool[0], locked_pool[0]

    if len(safe_pal) >= 2:
        by_l = sorted(safe_pal, key=_hex_cie_lightness)
        dark_cands = [hx for hx in by_l if _hex_cie_lightness(hx) <= 45.0]
        bg_hex = dark_cands[0] if dark_cands else default_dark
        light_cands = [hx for hx in reversed(by_l) if _hex_delta_e(bg_hex, hx) >= 38.0 and _hex_cie_lightness(hx) >= 72.0]
        fg_hex = light_cands[0] if light_cands else default_light
        if _hex_delta_e(bg_hex, fg_hex) >= 38.0:
            return bg_hex, fg_hex

    pal_set = {str(c).upper() for c in colors}
    if "#C8232C" in pal_set or "#A62E2A" in pal_set or "#6E1E29" in pal_set:
        bg_hex = "#A62E2A"  # Deep Festive Crimson (L* ~ 36.8 <= 45, Delta-E ~ 69 vs Warm Ivory)
    else:
        bg_hex = default_dark  # Slate Navy #28374E / Midnight Navy #1B3644 (L* ~ 21-23 <= 45)
    fg_hex = default_light  # Warm Ivory #F6F1E3 / #FAF7F0 (L* ~ 95-97, Delta-E >= 69)
    return bg_hex, fg_hex


def _choose_shadowbox_plaque_colors(
    masks: Sequence[np.ndarray],
    colors: Sequence[str],
    plaque_mask: np.ndarray,
    custom_palette: Optional[Sequence[str]] = None,
    *,
    palette_locked: bool = False,
) -> Tuple[str, str]:
    """Choose dark solid backing + light single-piece stencil front harmonized with the card palette."""
    del masks, plaque_mask
    return _choose_stencil_plaque_colors(
        colors,
        custom_palette=custom_palette,
        default_dark="#28374E",
        default_light="#F6F1E3",
        palette_locked=bool(palette_locked),
    )


def _is_full_sheet_perimeter_mask(mask: np.ndarray) -> bool:
    """Return True when mask covers >=85% along all 4 outer canvas edges."""
    if mask.ndim != 2 or mask.shape[0] < 4 or mask.shape[1] < 4:
        return False
    m = mask > 0
    return min(
        float(m[:2, :].any(axis=0).mean()),
        float(m[-2:, :].any(axis=0).mean()),
        float(m[:, :2].any(axis=1).mean()),
        float(m[:, -2:].any(axis=1).mean()),
    ) >= 0.85


def _weld_shadowbox_banner(
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    ppm: float,
    target_w_mm: float,
    target_h_mm: float,
    custom_text: str,
    *,
    pad_px: int = 25,
    frame_shape: Optional[str] = None,
    enable_pen_accents: bool = False,
    custom_palette: Optional[Sequence[str]] = None,
    palette_locked: bool = False,
    font_style: str = "auto",
    lettering_mode: str = "stencil_cutout",
    allow_multipiece_applique: bool = False,
    palette_finishes: Optional[Dict[str, str]] = None,
    prompt: str = "",
    style_profile: str = "classic",
    amodal_protected_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Weld a cut-only contrasting greeting plaque + cut letters cleanly inside a shadowbox lower aperture."""
    clean_text = " ".join((custom_text or "").strip().split())
    if not clean_text or not CUTTABLE_TEXT_RE.fullmatch(clean_text):
        raise ValueError(
            "Custom text must use cuttable ASCII letters, numbers, and basic punctuation "
            "(emoji and non-Latin glyphs cannot be cut cleanly on cardstock)."
        )
    if not masks:
        raise ValueError("Cannot weld greeting plaque onto an empty layer stack.")

    ppm_f = max(float(ppm), 1e-6)
    H, W = masks[0].shape[:2]
    w_mm = float(target_w_mm) if float(target_w_mm) > 0.0 else (float(W) / ppm_f)
    h_mm = float(target_h_mm) if float(target_h_mm) > 0.0 else (float(H) / ppm_f)

    eff_font = normalize_font_style_name(
        font_style,
        prompt=prompt,
        custom_text=clean_text,
        mode="shadowbox_framed",
        frame_shape=frame_shape or "",
    )
    raw_let_mode = str(lettering_mode or "stencil_cutout").strip().lower() or "stencil_cutout"
    if raw_let_mode not in VALID_LETTERING_MODES:
        raw_let_mode = "stencil_cutout"
    use_applique = (raw_let_mode == "applique_letters") and bool(allow_multipiece_applique)
    eff_lettering_mode = "applique_letters" if use_applique else "stencil_cutout"

    back_hex, top_hex = _choose_shadowbox_plaque_colors(
        masks,
        colors,
        np.ones((1, 1), dtype=bool),
        custom_palette=custom_palette,
        palette_locked=bool(palette_locked),
    )
    top_finish = _resolve_hex_finish(top_hex, palette_finishes)
    is_glitter_text = top_finish == "glitter"
    eff_bridge_mm = max(float(GLITTER_MIN_PEEL_NECK_MM) + 0.19, 1.54) if is_glitter_text else 1.09
    eff_web_mm = max(float(GLITTER_MIN_PEEL_NECK_MM) + 0.17, 1.52) if is_glitter_text else 1.09

    ap_win = _shadowbox_aperture_window(H, W, int(pad_px), ppm_f, frame_shape)
    edt_ap_mm = distance_transform_edt(ap_win) / ppm_f
    ys_ap, _ = np.where(ap_win)
    if len(ys_ap) == 0:
        y_ap_top, y_ap_bot = int(pad_px), H - int(pad_px) - 1
    else:
        y_ap_top, y_ap_bot = int(ys_ap.min()), int(ys_ap.max())
    ap_h = max(1, y_ap_bot - y_ap_top + 1)

    # Compute topmost underlying foam-floor layer index at every pixel so FLAT_GLUE plaques never straddle a 1.5mm
    # FOAM_TAPE cliff (while freely seating across coplanar FLAT_GLUE applique accents on the same snowdrift terrace!)
    top_idx_map = np.full((H, W), -1, dtype=np.int16)
    has_foam_bondings = any(
        l_i < len(bondings) and str(bondings[l_i]).strip().upper() == "FOAM_TAPE"
        for l_i in range(1, len(masks))
    )
    for l_i, m_i in enumerate(masks):
        if (not has_foam_bondings) or l_i == 0 or (l_i < len(bondings) and str(bondings[l_i]).strip().upper() == "FOAM_TAPE"):
            top_idx_map[m_i > 0] = int(l_i)
    ap_inner = edt_ap_mm >= 3.0
    upper_art = np.zeros((H, W), dtype=bool)
    for m in masks[1:]:
        if not _is_full_sheet_perimeter_mask(m):
            upper_art |= ((m > 0) & ap_inner)
    edt_art_mm = (
        (distance_transform_edt(~upper_art) / ppm_f)
        if upper_art.any()
        else np.full((H, W), 999.0, dtype=np.float32)
    )

    line_splits = _split_greeting_lines(clean_text)
    is_compact_shadowbox = w_mm <= 142.0
    frame_sh_l = str(frame_shape or "").strip().lower()
    is_curved_frame = frame_sh_l not in ("", "none", "square", "rectangle")
    has_counter_glyphs = any(ch in "ABDOPQRabdegopq04689@#%&$" for ch in clean_text)

    # Search descending font sizes to select the largest peel-safe greeting fitting inside the aperture
    has_lower_punct = any(c.islower() for c in clean_text)
    max_cap_mm = 17.5 if len(clean_text) <= 6 else 14.0
    max_fpx = max(24, min(88 if len(clean_text) <= 6 else 72, int(round(max_cap_mm * ppm_f))))
    min_fpx = max(18, int(round((7.4 if has_lower_punct else 6.4) * ppm_f)))
    step_fpx = -4 if len(clean_text) >= 18 else -2
    font_steps = list(range(max_fpx, min_fpx - 1, step_fpx))

    # Tuple: (rank_key, plq_loc, top_loc, n_apertures_or_holes, n_outer_cc, y0, x0, pad_loc)
    best_choice: Optional[Tuple[Tuple[int, int, float, int, int, float, float], np.ndarray, np.ndarray, int, int, int, int, int]] = None
    best_win_meta: Optional[Tuple[Tuple[str, ...], int, float, float, float, float, bool]] = None
    crop_cache_sb: Dict[Tuple[Tuple[str, ...], int, float, float], Tuple[Optional[np.ndarray], Tuple[int, float, float]]] = {}
    st_cache_sb: Dict[Tuple[Tuple[str, ...], int, float, float], Optional[Dict[str, Any]]] = {}

    has_secondary_loop = any(ch in "&$" for ch in clean_text)
    if use_applique:
        web_passes = (
            ((1.35, 3.2, 1.35, 0.85, False), (1.35, 3.05, 0.65, 0.52, False))
            if is_glitter_text
            else ((1.06, 3.05, 1.35, 0.82, False), (1.02, 3.05, 1.18, 0.76, False), (1.02, 3.05, 0.60, 0.50, False))
        )
    elif is_glitter_text:
        web_passes = (
            ((1.48, 3.2, 2.20, 1.15, False), (1.45, 3.2, 1.25, 0.88, False), (1.45, 3.05, 0.60, 0.50, True))
            if has_secondary_loop
            else ((1.48, 3.2, 2.20, 1.15, False), (1.45, 3.2, 1.40, 0.90, True), (1.45, 3.05, 0.60, 0.50, True))
        )
    else:
        web_passes = (
            (
                (1.06, 3.05, 1.85, 1.02, False),
                (1.06, 3.05, 1.50, 0.90, False),
                (1.06, 3.05, 1.05, 0.70, False),
                (1.02, 3.05, 1.50, 0.90, False),
                (1.02, 3.05, 0.90, 0.65, False),
                (1.06, 3.05, 0.65, 0.52, True),
            )
            if has_secondary_loop
            else (
                (1.06, 3.05, 1.85, 1.02, False),
                (1.06, 3.05, 1.50, 0.90, False),
                (1.02, 3.05, 1.50, 0.90, False),
                (1.06, 3.05, 1.30, 0.80, True),
                (1.06, 3.05, 0.65, 0.52, True),
            )
        )
    for min_web_check, min_ap_mm2, min_c_area, min_c_diam, allow_dust in web_passes:
        for lines in line_splits:
            longest_line_chars = max((len(ln) for ln in lines), default=len(clean_text))
            use_compact_budget = is_compact_shadowbox and (len(lines) >= 2 or longest_line_chars >= 8)
            cur_track_mm = (
                ((1.20 if eff_font == "storybook_display" else 1.12) if use_compact_budget else 1.32)
                if not is_glitter_text
                else (1.52 if use_compact_budget else 1.56)
            )
            if use_applique:
                cur_track_mm = max(cur_track_mm, 1.15)
            cur_gap_mm = 1.60 if use_compact_budget else 2.50
            halo_mm = 2.20 if use_compact_budget else 2.80
            min_border_mm = 2.15 if use_compact_budget else 2.55
            halo_px = max(5, int(round(halo_mm * ppm_f)))
            y_band_lo = y_ap_top + int(round((0.60 if use_compact_budget else 0.68) * ap_h))
            y_target_cy = float(y_ap_top) + (0.78 if use_compact_budget else 0.82) * float(ap_h)

            for fpx in font_steps:
                if (not is_glitter_text) and min_web_check < 1.05 and fpx < int(round(9.4 * ppm_f)):
                    continue
                sb_key = (tuple(lines), int(fpx), round(cur_track_mm, 3), round(cur_gap_mm, 3))
                if sb_key in crop_cache_sb:
                    crop, raw_ctr = crop_cache_sb[sb_key]
                else:
                    crop = _render_tracked_cuttable_lines(
                        lines,
                        fpx,
                        ppm_f,
                        track_mm=cur_track_mm,
                        gap_mm=cur_gap_mm,
                        stencil_mode=(not use_applique),
                        font_style=eff_font,
                        paper_finish=top_finish,
                        prompt=prompt,
                        mode="shadowbox_framed",
                        frame_shape=frame_shape or "",
                        max_w_px=max(16, W - 2 * (halo_px + 4) - 4),
                    )
                    raw_ctr = measure_raw_counter_holes(crop, ppm_f) if (crop is not None and has_counter_glyphs) else (0, 0.0, 0.0)
                    crop_cache_sb[sb_key] = (crop, raw_ctr)
                if crop is None:
                    continue
                if has_counter_glyphs:
                    n_raw_h, min_raw_a, min_raw_d = raw_ctr
                    if n_raw_h < 1 or min_raw_a < min_c_area or min_raw_d < min_c_diam:
                        continue
                th, tw = crop.shape[:2]
                # Guarantee >= 2.2-2.8 mm solid border around all cutouts & >= 13.5 mm plaque height
                eff_halo_mm = max(halo_mm, 0.5 * max(0.0, 13.5 - float(th) / ppm_f))
                eff_halo_px = max(halo_px, int(round(eff_halo_mm * ppm_f)))
                cur_pad = eff_halo_px + 4
                ph, pw = th + 2 * cur_pad, tw + 2 * cur_pad
                if pw + 4 >= W or ph + 4 >= ap_h:
                    continue
                if float(crop.sum()) / (ppm_f * ppm_f) < 25.0:
                    continue
                # Build symmetrical rounded pill/banner plaque
                rect_loc = np.zeros((ph, pw), dtype=bool)
                rect_loc[cur_pad:cur_pad + th, cur_pad:cur_pad + tw] = True
                plq_loc = _keep_largest_cc(binary_fill_holes(_smooth_dilate(rect_loc, eff_halo_mm * ppm_f)))
                let_loc = np.zeros((ph, pw), dtype=bool)
                let_loc[cur_pad:cur_pad + th, cur_pad:cur_pad + tw] = crop
                if use_compact_budget and is_curved_frame:
                    pys_p, pxs_p = np.where(plq_loc)
                    if len(pys_p) > 0:
                        py_a, py_b = int(pys_p.min()), int(pys_p.max())
                        px_a, px_b = int(pxs_p.min()), int(pxs_p.max())
                        cr_px = 4.2 * ppm_f
                        bw_p, bh_p = float(px_b - px_a + 1), float(py_b - py_a + 1)
                        if bh_p > 2.0 * cr_px + 6.0 and bw_p > 2.0 * cr_px + 6.0:
                            yy_g, xx_g = np.ogrid[:ph, :pw]
                            cx_p, cy_p = 0.5 * float(px_a + px_b), 0.5 * float(py_a + py_b)
                            half_iw = max(0.0, 0.5 * (bw_p - 1.0) - cr_px)
                            half_ih = max(0.0, 0.5 * (bh_p - 1.0) - cr_px)
                            rr_sdf = np.hypot(
                                np.maximum(0.0, np.abs(xx_g - cx_p) - half_iw),
                                np.maximum(0.0, np.abs(yy_g - cy_p) - half_ih),
                            )
                            rr_msk = (rr_sdf <= cr_px + 0.25) & plq_loc
                            if rr_msk[let_loc].all():
                                d_rr_mm = distance_transform_edt(rr_msk)[let_loc].min() / ppm_f
                                if float(d_rr_mm) >= min_border_mm:
                                    plq_loc = _keep_largest_cc(rr_msk)
                plq_area_px = int(plq_loc.sum())
                if plq_area_px <= 0:
                    continue

                # Pre-screen horizontal/vertical fit and aperture clearance BEFORE heavy stencil bridging
                x0 = (W - tw) // 2
                px0 = x0 - cur_pad
                if px0 < 0 or px0 + pw > W:
                    continue
                y_max_start = min(H - th - cur_pad - 1, y_ap_bot - th - eff_halo_px - max(2, int(round(1.5 * ppm_f))))
                y_min_start = max(
                    cur_pad,
                    y_ap_top + int(round((0.58 if use_compact_budget else 0.64) * ap_h)),
                    y_band_lo - int(round(3.0 * ppm_f)),
                )
                if y_max_start < y_min_start:
                    continue
                step_y = max(2, int(round(1.5 * ppm_f)))
                y_cands = list(range(y_min_start, y_max_start + 1, step_y))
                if y_max_start not in y_cands:
                    y_cands.append(y_max_start)
                if not any(
                    0 <= (y_c - cur_pad)
                    and (y_c - cur_pad + ph) <= H
                    and float(edt_ap_mm[(y_c - cur_pad):(y_c - cur_pad + ph), px0:px0 + pw][plq_loc].min()) >= 2.2
                    for y_c in y_cands
                ):
                    continue

                if use_applique:
                    eff_app_neck = max(float(GLITTER_MIN_PEEL_NECK_MM), 1.35) if is_glitter_text else max(1.06, float(min_web_check))
                    let_clean = _fill_subkerf_aa_holes(let_loc, ppm_f, max_speck_mm2=0.45)
                    # Prune tiny stray sub-1.05 mm^2 specks before cuttable validation
                    n_lc, cc_lc, st_lc, _ = cv2.connectedComponentsWithStats(let_clean.astype(np.uint8), connectivity=8)
                    for l_i in range(1, n_lc):
                        if (float(st_lc[l_i, cv2.CC_STAT_AREA]) / (ppm_f * ppm_f)) < 1.05:
                            let_clean[cc_lc == l_i] = False
                    if not let_clean.any():
                        continue
                    if not validate_cuttable_glyph_mask(
                        let_clean,
                        ppm_f,
                        min_neck_mm=eff_app_neck,
                        min_max_w_mm=1.65,
                        min_area_mm2=8.0,
                        min_comp_area_mm2=1.05,
                    ):
                        reinf_loc = reinforce_glyph_pinches(let_clean, ppm_f, min_neck_mm=max(1.12, eff_app_neck), clip_mask=plq_loc)
                        reinf_loc = _fill_subkerf_aa_holes(reinf_loc, ppm_f, max_speck_mm2=0.45)
                        if not validate_cuttable_glyph_mask(
                            reinf_loc,
                            ppm_f,
                            min_neck_mm=max(1.02, eff_app_neck - 0.06),
                            min_max_w_mm=1.65,
                            min_area_mm2=8.0,
                            min_comp_area_mm2=1.05,
                        ):
                            continue
                        let_clean = reinf_loc
                    plq_bg_loc = plq_loc
                    top_fg_loc = let_clean
                    n_outer_loc = int(cv2.connectedComponents(top_fg_loc.astype(np.uint8), connectivity=8)[0] - 1)
                    n_ap_loc = _count_real_interior_holes(top_fg_loc, ppm_f, min_hole_mm2=0.90)
                else:
                    if sb_key in st_cache_sb:
                        st_loc = st_cache_sb[sb_key]
                    else:
                        try:
                            st_loc = build_stencil_plaque_layer(
                                plq_loc,
                                let_loc,
                                ppm_f,
                                bridge_w_mm=eff_bridge_mm,
                                min_border_mm=min_border_mm,
                                min_web_mm=eff_web_mm,
                                paper_finish=top_finish,
                                font_style=eff_font,
                            )
                        except AssertionError:
                            st_loc = None
                        st_cache_sb[sb_key] = st_loc
                    if st_loc is None:
                        continue
                    plq_bg_loc = st_loc["plaque_bg_mask"]
                    top_fg_loc = st_loc["stencil_fg_mask"]
                    n_ap_loc = int(st_loc["expected_text_apertures"])
                    n_outer_loc = 1
                    if not validate_stencil_plaque_mask(
                        top_fg_loc,
                        ppm_f,
                        min_web_mm=min_web_check,
                        min_aperture_mm2=min_ap_mm2,
                        min_sliver_mm=0.80,
                        min_expected_apertures=n_ap_loc,
                        allow_raster_dust=bool(allow_dust),
                    ):
                        continue
                plq_area_px = int(plq_bg_loc.sum())

                for y0 in y_cands:
                    py0 = y0 - cur_pad
                    if py0 < 0 or py0 + ph > H:
                        continue
                    min_clr = float(edt_ap_mm[py0:py0 + ph, px0:px0 + pw][plq_bg_loc].min())
                    if min_clr < 2.2:
                        continue
                    sub_top = top_idx_map[py0:py0 + ph, px0:px0 + pw][plq_bg_loc]
                    valid_top = sub_top[sub_top >= 0]
                    if valid_top.size == 0:
                        continue
                    dom_cnt = int(np.bincount(valid_top).max())
                    coplanar_frac = float(dom_cnt) / float(plq_area_px)
                    is_flat_coplanar = 1 if coplanar_frac >= 0.999 else 0
                    non_coplanar_mm2 = float(max(0, plq_area_px - dom_cnt)) / (ppm_f * ppm_f)
                    ov_art_mm2 = float((upper_art[py0:py0 + ph, px0:px0 + pw] & plq_bg_loc).sum()) / (ppm_f * ppm_f)
                    clr_tier = (
                        (1 if min_clr >= 2.25 else 0)
                        if use_compact_budget
                        else (2 if min_clr >= 4.0 else (1 if min_clr >= 2.6 else 0))
                    )
                    ov_bucket = -round(max(ov_art_mm2, non_coplanar_mm2) / 4.0, 1)
                    min_art_clr = float(edt_art_mm[py0:py0 + ph, px0:px0 + pw][plq_bg_loc].min())
                    art_clr_tier = 1 if (ov_art_mm2 <= 0.01 and min_art_clr >= 2.2) else 0
                    cy_dist_mm = abs((float(y0) + 0.5 * float(th)) - y_target_cy) / ppm_f
                    rank_key = (
                        is_flat_coplanar,
                        clr_tier,
                        ov_bucket,
                        art_clr_tier,
                        int(fpx),
                        -round(cy_dist_mm / 3.0, 1),
                        round(min_clr, 2),
                    )
                    if best_choice is None or rank_key > best_choice[0]:
                        best_choice = (
                            rank_key,
                            plq_bg_loc,
                            top_fg_loc,
                            n_ap_loc,
                            n_outer_loc,
                            int(y0),
                            int(x0),
                            int(cur_pad),
                        )
                        best_win_meta = (
                            tuple(lines),
                            int(fpx),
                            float(cur_track_mm),
                            float(cur_gap_mm),
                            float(eff_halo_mm),
                            float(min_border_mm),
                            bool(use_compact_budget),
                        )
                # Font sizes fpx are descending; once we achieve flat-coplanar top clearance with zero art overlap,
                # smaller fpx values cannot improve (is_flat_coplanar, clr_tier, ov_bucket, art_clr_tier, fpx).
                max_clr_tier = 1 if use_compact_budget else 2
                if (
                    best_choice is not None
                    and best_choice[0][0] >= 1
                    and best_choice[0][1] >= max_clr_tier
                    and best_choice[0][2] >= -0.05
                    and best_choice[0][3] >= 1
                ):
                    break
            if is_compact_shadowbox and best_choice is not None and best_choice[0][0] >= 1 and best_choice[0][1] >= 1:
                break
        if best_choice is not None and best_choice[0][0] >= 1:
            break

    if best_choice is None:
        if use_applique:
            raise ValueError(
                "Custom applique greeting text is too long or delicate to cut cleanly inside this shadowbox frame aperture "
                "(strokes must stay >= 1.02 mm and fit cleanly inside the mat opening). "
                "Shorten the text or choose a larger size preset."
            )
        raise ValueError(
            "Custom greeting text is too long or fine to cut cleanly inside this shadowbox frame aperture "
            "(stencil webs/bridges must stay >= 1.06 mm and fit cleanly inside the mat opening). "
            "Shorten the text or choose a larger size preset."
        )

    _, plq_loc_win, top_fg_loc_win, expected_apertures, expected_outer_cc, y0_win, x0_win, pad_loc_win = best_choice
    ph_w, pw_w = plq_loc_win.shape[:2]
    back_plaque = np.zeros((H, W), dtype=bool)
    front_text_mask = np.zeros((H, W), dtype=bool)
    py0_w, px0_w = y0_win - pad_loc_win, x0_win - pad_loc_win
    back_plaque[py0_w:py0_w + ph_w, px0_w:px0_w + pw_w] = plq_loc_win
    front_text_mask[py0_w:py0_w + ph_w, px0_w:px0_w + pw_w] = top_fg_loc_win

    # Mount dark backing plaque with centered FOAM_TAPE (or flush FLAT_GLUE on contour_relief / >3-hero stacks);
    # single-piece stencil front or applique letters glue flat (FLAT_GLUE)
    is_framed_ap = str(frame_shape or "").strip().lower() not in ("", "none")
    is_contour_sb = str(style_profile or "classic").strip().lower() == "contour_relief"
    centered_foam_cnt = sum(
        1
        for i in range(1, len(masks))
        if (i < len(bondings) and str(bondings[i]).upper() == "FOAM_TAPE" and not _is_full_sheet_perimeter_mask(masks[i]))
    )
    plaque_bonding = (
        "FLAT_GLUE"
        if is_contour_sb
        else ("FOAM_TAPE" if ((not is_framed_ap) or centered_foam_cnt < 3) else "FLAT_GLUE")
    )

    out_m = [m.copy() for m in masks] + [back_plaque, front_text_mask]
    out_c = list(colors) + [back_hex, top_hex]
    out_b = list(bondings) + [plaque_bonding, "FLAT_GLUE"]

    plaque_idx = len(out_m) - 2
    text_idx = len(out_m) - 1
    if not use_applique:
        stencil_cc = int(cv2.connectedComponents(front_text_mask.astype(np.uint8), connectivity=8)[0] - 1)
        assert stencil_cc == 1, f"Shadowbox stencil front must be 1 piece, got {stencil_cc}"

    plaque_art = condition_organic_silhouette_16ppm(
        back_plaque,
        w_mm=w_mm,
        h_mm=h_mm,
        src_ppm=ppm_f,
        target_ppm=16.0,
        min_neck_mm=0.0,
        anchor_to_bottom_or_frame=False,
        allow_applique_islands=False,
        fill_hex=back_hex,
        name=f"L{plaque_idx:02d}_Greeting_Plaque",
    )
    letters_d_pt, letters_rings_mm, _ = _vectorize_cut_letters_16ppm(
        front_text_mask, w_mm, h_mm, ppm_f, min_neck_mm=eff_web_mm
    )
    # Upgrade winning stencil plaque & typography to native 16-ppm TrueType glyph rendering (eliminates 5-ppm stem waviness)
    if (not use_applique) and ppm_f < 14.0 and best_win_meta is not None:
        try:
            hi_ppm_b = 16.0
            lines_w, fpx_w, track_w, gap_w, halo_mm_w, min_b_w, compact_w = best_win_meta
            fpx_16 = max(36, int(round(float(fpx_w) * hi_ppm_b / ppm_f)))
            crop_16 = _render_tracked_cuttable_lines(
                list(lines_w),
                fpx_16,
                hi_ppm_b,
                track_mm=max(track_w, 1.24 if not is_glitter_text else 1.54),
                gap_mm=gap_w,
                stencil_mode=True,
                font_style=eff_font,
                paper_finish=top_finish,
                prompt=prompt,
                mode="shadowbox_framed",
                frame_shape=frame_shape or "",
            )
            if crop_16 is not None and crop_16.any():
                th16, tw16 = crop_16.shape[:2]
                halo16_px = max(8, int(round(halo_mm_w * hi_ppm_b)))
                pad16 = halo16_px + 8
                ph16, pw16 = th16 + 2 * pad16, tw16 + 2 * pad16
                rect16 = np.zeros((ph16, pw16), dtype=bool)
                rect16[pad16:pad16 + th16, pad16:pad16 + tw16] = True
                plq16 = _keep_largest_cc(binary_fill_holes(_smooth_dilate(rect16, halo_mm_w * hi_ppm_b)))
                let16 = np.zeros((ph16, pw16), dtype=bool)
                let16[pad16:pad16 + th16, pad16:pad16 + tw16] = crop_16
                if compact_w and is_curved_frame:
                    pys16, pxs16 = np.where(plq16)
                    if len(pys16) > 0:
                        py_a16, py_b16 = int(pys16.min()), int(pys16.max())
                        px_a16, px_b16 = int(pxs16.min()), int(pxs16.max())
                        cr16 = 4.2 * hi_ppm_b
                        bw16, bh16 = float(px_b16 - px_a16 + 1), float(py_b16 - py_a16 + 1)
                        if bh16 > 2.0 * cr16 + 10.0 and bw16 > 2.0 * cr16 + 10.0:
                            yy16, xx16 = np.ogrid[:ph16, :pw16]
                            cx16, cy16 = 0.5 * float(px_a16 + px_b16), 0.5 * float(py_a16 + py_b16)
                            hiw16 = max(0.0, 0.5 * (bw16 - 1.0) - cr16)
                            hih16 = max(0.0, 0.5 * (bh16 - 1.0) - cr16)
                            rr16 = (np.hypot(np.maximum(0.0, np.abs(xx16 - cx16) - hiw16), np.maximum(0.0, np.abs(yy16 - cy16) - hih16)) <= cr16 + 0.5) & plq16
                            if rr16[let16].all() and float(distance_transform_edt(rr16)[let16].min() / hi_ppm_b) >= min_b_w:
                                plq16 = _keep_largest_cc(rr16)
                req_web16 = max(eff_web_mm, 1.24 if not is_glitter_text else 1.54)
                st16 = build_stencil_plaque_layer(
                    plq16,
                    let16,
                    hi_ppm_b,
                    bridge_w_mm=max(eff_bridge_mm, req_web16),
                    min_border_mm=min_b_w,
                    min_web_mm=req_web16,
                    paper_finish=top_finish,
                    font_style=eff_font,
                )
                fg16 = _fill_subkerf_aa_holes(st16["stencil_fg_mask"], hi_ppm_b, max_speck_mm2=1.25)
                bg16 = st16["plaque_bg_mask"]
                ok_16 = validate_stencil_plaque_mask(
                    fg16,
                    hi_ppm_b,
                    min_web_mm=(1.15 if not is_glitter_text else 1.46),
                    min_aperture_mm2=2.50,
                    min_sliver_mm=0.80,
                    min_expected_apertures=int(expected_apertures),
                    allow_raster_dust=True,
                )
                H16 = max(16, int(round(h_mm * hi_ppm_b)))
                W16 = max(16, int(round(w_mm * hi_ppm_b)))
                cy_mm_w = (float(py0_w) + 0.5 * float(ph_w)) / ppm_f
                cx_mm_w = (float(px0_w) + 0.5 * float(pw_w)) / ppm_f
                py0_16 = int(round(cy_mm_w * hi_ppm_b - 0.5 * float(ph16)))
                px0_16 = int(round(cx_mm_w * hi_ppm_b - 0.5 * float(pw16)))
                if ok_16 and 0 <= py0_16 and py0_16 + ph16 <= H16 and 0 <= px0_16 and px0_16 + pw16 <= W16:
                    full_bg16 = np.zeros((H16, W16), dtype=bool)
                    full_fg16 = np.zeros((H16, W16), dtype=bool)
                    full_bg16[py0_16:py0_16 + ph16, px0_16:px0_16 + pw16] = bg16
                    full_fg16[py0_16:py0_16 + ph16, px0_16:px0_16 + pw16] = fg16
                    d_16_try, r_16_try, _ = _vectorize_cut_letters_16ppm(full_fg16, w_mm, h_mm, hi_ppm_b, min_neck_mm=eff_web_mm)
                    if d_16_try and _count_cubic_outer_and_holes(d_16_try) == (1, int(expected_apertures)):
                        p_16_art = condition_organic_silhouette_16ppm(
                            full_bg16,
                            w_mm=w_mm,
                            h_mm=h_mm,
                            src_ppm=hi_ppm_b,
                            target_ppm=16.0,
                            min_neck_mm=0.0,
                            anchor_to_bottom_or_frame=False,
                            allow_applique_islands=False,
                            fill_hex=back_hex,
                            name=f"L{plaque_idx:02d}_Greeting_Plaque",
                        )
                        if p_16_art.get("d_pt"):
                            plaque_art = p_16_art
                            letters_d_pt = d_16_try
                            letters_rings_mm = r_16_try
        except Exception:
            pass

    # Zero pen glue guides on cut-only default or stencil_cutout; Mode-B guides only when opted in for applique_letters
    pen_guides: List[Dict[str, Any]] = (
        extract_placement_guide_polylines(front_text_mask, ppm_f, host_layer_idx=plaque_idx)
        if (use_applique and bool(enable_pen_accents))
        else []
    )
    text_style_val = "loose_letters" if use_applique else "stencil_cutout"
    text_layer_name = (
        f"L{text_idx:02d}_FlatGlue_Greeting_Text"
        if use_applique
        else f"L{text_idx:02d}_FlatGlue_Greeting_Stencil_Text"
    )
    return {
        "masks": out_m,
        "colors": out_c,
        "bondings": out_b,
        "pen_draw_paths": pen_guides,
        "ppm": ppm_f,
        "target_w_mm": round(w_mm, 2),
        "target_h_mm": round(h_mm, 2),
        "banner_layers_pinned": 2,
        "shift_dx_px": 0,
        "shift_dy_px": 0,
        "text_style": text_style_val,
        "font_style": eff_font,
        "lettering_mode": eff_lettering_mode,
        "plaque_layer_idx": plaque_idx,
        "text_layer_idx": text_idx,
        "text_layer_name": text_layer_name,
        "text_piece_count": int(expected_outer_cc),
        "expected_text_outer_cc": int(expected_outer_cc),
        "expected_text_apertures": int(expected_apertures),
        "expected_text_holes": int(expected_apertures),
        "plaque_d_pt": str(plaque_art.get("d_pt") or ""),
        "plaque_rings_mm": list(plaque_art.get("rings_mm") or []),
        "letters_d_pt": letters_d_pt,
        "letters_rings_mm": letters_rings_mm,
    }


def weld_banner(
    masks: List[np.ndarray],
    colors: List[str],
    bondings: List[str],
    ppm: float,
    target_w_mm: float,
    target_h_mm: float,
    custom_text: str,
    max_w_mm: Optional[float] = None,
    max_h_mm: Optional[float] = None,
    enable_pen_accents: bool = False,
    mode: str = "diecut_cake_topper",
    frame_shape: Optional[str] = None,
    pad_px: int = 25,
    custom_palette: Optional[Sequence[str]] = None,
    palette_locked: bool = False,
    font_style: str = "auto",
    lettering_mode: str = "stencil_cutout",
    allow_multipiece_applique: bool = False,
    palette_finishes: Optional[Dict[str, str]] = None,
    prompt: str = "",
    style_profile: str = "classic",
    amodal_protected_indices: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Weld a continuous multi-word custom text banner onto a die-cut stack or shadowbox lower aperture."""
    if str(mode or "").strip().lower() == "shadowbox_framed":
        return _weld_shadowbox_banner(
            masks,
            colors,
            bondings,
            float(ppm),
            float(target_w_mm),
            float(target_h_mm),
            custom_text,
            pad_px=int(pad_px),
            frame_shape=frame_shape,
            enable_pen_accents=bool(enable_pen_accents),
            custom_palette=custom_palette,
            palette_locked=bool(palette_locked),
            font_style=font_style,
            lettering_mode=lettering_mode,
            allow_multipiece_applique=bool(allow_multipiece_applique),
            palette_finishes=palette_finishes,
            prompt=prompt,
            style_profile=style_profile,
        )
    eff_font = normalize_font_style_name(
        font_style,
        prompt=prompt,
        custom_text=custom_text,
        mode=mode,
        frame_shape=frame_shape or "",
    )
    raw_let_mode = str(lettering_mode or "stencil_cutout").strip().lower() or "stencil_cutout"
    if raw_let_mode not in VALID_LETTERING_MODES:
        raw_let_mode = "stencil_cutout"
    use_applique = (raw_let_mode == "applique_letters") and bool(allow_multipiece_applique)
    eff_lettering_mode = "applique_letters" if use_applique else "stencil_cutout"

    res = weld_unified_banner_onto_craft(
        {
            "masks": masks,
            "colors": colors,
            "bondings": bondings,
            "ppm": ppm,
            "target_w_mm": target_w_mm,
            "target_h_mm": target_h_mm,
        },
        custom_text,
        include_preview=False,
        enable_pen_accents=bool(enable_pen_accents),
        stencil_mode=(not use_applique),
    )
    shift_dx_px, shift_dy_px = _measure_mask_shift(masks, res["masks"], start_idx=2)
    out_m = [m.copy() for m in res["masks"]]
    out_c = list(res["colors"])
    out_b = list(res["bondings"])
    out_p = [dict(p) for p in res.get("pen_draw_paths", [])]
    pinned = int(res.get("banner_layers_pinned", 2))
    if palette_locked:
        n_preserve = min(len(colors), max(0, len(out_c) - pinned))
        for _ci in range(n_preserve):
            out_c[_ci] = colors[_ci]
    ppm_b = float(res.get("ppm", ppm))
    if out_m and ppm_b > 0.0:
        H_b, W_b = out_m[0].shape
        ppm_clamped, out_p = clamp_diecut_bounds(
            W_b, H_b, ppm_b, out_p, max_w_mm=max_w_mm, max_h_mm=max_h_mm
        )
        if ppm_clamped != ppm_b:
            ppm_b = ppm_clamped
            res["ppm"] = ppm_clamped
            res["target_w_mm"] = round(float(W_b) / ppm_clamped, 2)
            res["target_h_mm"] = round(float(H_b) / ppm_clamped, 2)
        if not (pinned >= 2 and len(out_m) >= 2):
            out_m, out_p = _ensure_welded_banner_cuttable(out_m, out_p, ppm_b, force_check=True)

    # Upgrade die-cut banner tail [L_plaque_bg, L_plaque_fg] using curated font_style & lettering_mode:
    # - stencil_cutout (default): 1-piece-per-sheet inverted stencil window with delicate 1.06-1.12 mm hair-bridges
    # - applique_letters (when allow_multipiece_applique=True): loose cut-out letters + optional Mode-B placement guides
    expected_apertures = 0
    expected_outer_cc = 1 if out_m else 0
    letters_d_pt = ""
    letters_rings_mm: List[Dict[str, Any]] = []
    top_finish = "matte"
    min_peel_neck_mm_out = 1.09
    if pinned >= 2 and len(out_m) >= 2 and ppm_b > 0.0:
        plq_idx_raw = len(out_m) - 2
        txt_idx_raw = len(out_m) - 1
        dark_bg_raw, light_fg_raw = _choose_stencil_plaque_colors(
            out_c[:plq_idx_raw],
            custom_palette=custom_palette,
            default_dark="#1B3644",
            default_light="#FAF7F0",
            palette_locked=bool(palette_locked),
        )
        if palette_locked:
            out_c[plq_idx_raw] = dark_bg_raw
            out_c[txt_idx_raw] = light_fg_raw
        else:
            sw_pair = match_real_cardstock_72([dark_bg_raw, light_fg_raw])
            out_c[plq_idx_raw] = sw_pair[0]["swatch_hex"]
            out_c[txt_idx_raw] = sw_pair[1]["swatch_hex"]

        top_finish = _resolve_hex_finish(out_c[txt_idx_raw], palette_finishes)
        is_glitter_text = top_finish == "glitter"

        is_compact_orn = (
            str(mode or "").strip().lower() == "diecut_ornament"
            and max_h_mm is not None
            and float(max_h_mm) <= 130.0
        )
        scale_h = 1.12 if is_compact_orn else 1.0
        base_bridge = max(float(GLITTER_MIN_PEEL_NECK_MM) + 0.19, 1.54) if is_glitter_text else 1.09
        base_web = max(float(GLITTER_MIN_PEEL_NECK_MM) + 0.17, 1.52) if is_glitter_text else 1.09
        eff_bridge_mm = round(base_bridge * scale_h, 2)
        eff_border_mm = round(2.25 * scale_h, 2)
        eff_web_mm = round(base_web * scale_h, 2)

        # Render curated font_style cleanly centered inside out_m[plq_idx_raw]
        plq_mask_cur = out_m[plq_idx_raw] > 0
        has_m1_sup = bool(plq_idx_raw >= 2 and not (plq_mask_cur & ~(out_m[1] > 0)).any())
        plq_sup = (out_m[1] > 0) if has_m1_sup else (out_m[0] > 0)
        chosen_letters_mask: Optional[np.ndarray] = None
        chosen_st_res: Optional[Dict[str, Any]] = None
        chosen_font_style: str = eff_font
        if plq_mask_cur.any():
            def _fast_edt_dc(m_b: np.ndarray) -> np.ndarray:
                pad_u8 = np.pad((m_b > 0).astype(np.uint8), 1, mode="constant", constant_values=0)
                return cv2.distanceTransform(pad_u8, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]

            def _fast_fill_dc(m_b: np.ndarray) -> np.ndarray:
                hm, wm = m_b.shape
                pad_u8 = np.zeros((hm + 2, wm + 2), dtype=np.uint8)
                pad_u8[1:-1, 1:-1] = (m_b > 0).astype(np.uint8)
                inv = (1 - pad_u8) * 255
                cv2.floodFill(inv, None, (0, 0), 128)
                return (pad_u8[1:-1, 1:-1] > 0) | (inv[1:-1, 1:-1] == 255)

            H_p, W_p = plq_mask_cur.shape[:2]
            ys_plq_all = np.where(plq_mask_cur)[0]
            plq_y0_edge = int(ys_plq_all.min()) if len(ys_plq_all) else 0
            clean_txt_b = " ".join((custom_text or "").strip().split())
            eff_max_h_mm = float(max_h_mm) if max_h_mm is not None else (JOY_XTRA_MAX_H_MM - 3.5)
            max_extra_mm = 22.0 if len(clean_txt_b) > 12 else 14.0
            extra_bot_px = (
                max(0, min(int(round(max_extra_mm * ppm_b)), int(math.floor(eff_max_h_mm * ppm_b)) - H_p))
                if ppm_b > 0.0
                else 0
            )
            edt_plq_mm = _fast_edt_dc(plq_mask_cur) / ppm_b
            safe_zone = edt_plq_mm >= max(1.85, eff_border_mm - 0.35)
            ys_sz, xs_sz = np.where(safe_zone)
            if len(ys_sz) == 0:
                ys_sz, xs_sz = np.where(plq_mask_cur)
            if len(ys_sz) > 0:
                sz_y0, sz_y1 = int(ys_sz.min()), int(ys_sz.max())
                sz_x0, sz_x1 = int(xs_sz.min()), int(xs_sz.max())
                avail_w_mm = max(20.0, float(sz_x1 - sz_x0 + 1) / ppm_b)
                avail_h_px = max(12, sz_y1 - sz_y0 + 1)
                cy_plq = 0.5 * float(sz_y0 + sz_y1)
                cx_plq = 0.5 * float(sz_x0 + sz_x1)
                if "\n" in (custom_text or ""):
                    raw_lc = [[ln.strip() for ln in (custom_text or "").splitlines() if ln.strip()]]
                elif " " in clean_txt_b and len(clean_txt_b) > 6:
                    raw_lc = _split_greeting_lines(clean_txt_b)
                else:
                    raw_lc = [[clean_txt_b]]
                line_cands_b: List[List[str]] = []
                seen_lc: set[Tuple[str, ...]] = set()
                for lc_item in raw_lc:
                    t_lc = tuple(lc_item)
                    if t_lc and t_lc not in seen_lc:
                        seen_lc.add(t_lc)
                        line_cands_b.append(lc_item)
                max_bf = max(22, min(72, int(round(13.5 * ppm_b))))
                std_min_bf = max(16, int(round(6.8 * ppm_b)))
                compact_min_bf = max(14, int(round(5.6 * ppm_b)))
                has_counters_b = any(ch in "ABDOPQRabdegopq04689@#%&$" for ch in clean_txt_b)
                is_auto_font = str(font_style or "auto").strip().lower() in ("", "auto")
                font_cands_b = [eff_font] + (["clean_sans"] if (is_auto_font and eff_font != "clean_sans") else [])
                crop_cache_dc: Dict[Tuple[Tuple[str, ...], int, str], Optional[np.ndarray]] = {}
                st_cache_dc: Dict[Tuple[Any, ...], Optional[Tuple[np.ndarray, Optional[Dict[str, Any]], np.ndarray, Optional[np.ndarray], Optional[np.ndarray], int]]] = {}
                r_exp = max(2, int(math.ceil((eff_border_mm + 0.35) * ppm_b)))
                halo_ext_px = max(2, int(math.ceil(2.1 * ppm_b)))
                canvas_safe_w_mm = max(
                    avail_w_mm,
                    float(max(24, W_p - 2 * (r_exp + halo_ext_px + 3))) / ppm_b,
                )
                exp_avail_w_mm = min(canvas_safe_w_mm, max(avail_w_mm + 2.6, min(118.0, avail_w_mm + 36.0)))
                max_dc_w_px = max(24, int(math.ceil((exp_avail_w_mm + 0.5) * ppm_b)))
                bf_schedule = [b for b in range(max_bf, compact_min_bf - 1, -3 if max_bf > 42 else -2)]
                if compact_min_bf not in bf_schedule:
                    bf_schedule.append(compact_min_bf)

                for pass_idx_b, (allow_expand_b, req_border_b, cur_min_bf, min_line_h_mm) in enumerate((
                    (False, eff_border_mm, std_min_bf, 6.2),
                    (True, eff_border_mm, std_min_bf, 6.2),
                    (False, min(eff_border_mm, 1.68), compact_min_bf, 0.0),
                    (True, min(eff_border_mm, 1.85), compact_min_bf, 0.0),
                )):
                    is_last_fallback_b = pass_idx_b == 3
                    cur_max_w_mm = exp_avail_w_mm if allow_expand_b else (avail_w_mm + 0.35)
                    for f_cand in font_cands_b:
                        for req_c_area, req_c_diam in ((1.45, 0.90), (0.0, 0.0)):
                            if not has_counters_b and req_c_area > 0.0:
                                continue
                            for cand_lines in line_cands_b:
                                for bf_px in bf_schedule:
                                    if bf_px < cur_min_bf:
                                        continue
                                    dc_key = (tuple(cand_lines), int(bf_px), str(f_cand))
                                    if dc_key in crop_cache_dc:
                                        c_arr = crop_cache_dc[dc_key]
                                    else:
                                        c_arr = _render_tracked_cuttable_lines(
                                            cand_lines,
                                            bf_px,
                                            ppm_b,
                                            track_mm=(1.32 if not is_glitter_text else 1.54) * scale_h,
                                            gap_mm=1.80,
                                            stencil_mode=(not use_applique),
                                            font_style=f_cand,
                                            paper_finish=top_finish,
                                            prompt=prompt,
                                            mode=mode,
                                            frame_shape=frame_shape or "",
                                            max_w_px=max_dc_w_px,
                                        )
                                        crop_cache_dc[dc_key] = c_arr
                                    if c_arr is None:
                                        continue
                                    ch, cw = c_arr.shape[:2]
                                    if min_line_h_mm > 0.0 and (float(ch) / ppm_b) < min_line_h_mm * float(len(cand_lines)):
                                        continue
                                    if has_counters_b and req_c_area > 0.0:
                                        n_rh_b, min_ra_b, min_rd_b = measure_raw_counter_holes(c_arr, ppm_b)
                                        if n_rh_b < 1 or min_ra_b < req_c_area or min_rd_b < req_c_diam:
                                            continue
                                    pad_lim_mm = 2.5 if allow_expand_b else 0.35
                                    bot_extra_h = extra_bot_px if allow_expand_b else 0
                                    if (cw / ppm_b) > cur_max_w_mm or ch > avail_h_px + max(2 if not allow_expand_b else 4, int(round(pad_lim_mm * ppm_b))) + bot_extra_h:
                                        continue

                                    eval_key = (dc_key, bool(allow_expand_b), round(float(req_border_b), 2), bool(is_last_fallback_b))
                                    if eval_key in st_cache_dc:
                                        cached_pack = st_cache_dc[eval_key]
                                        if cached_pack is None:
                                            continue
                                        cand_full, chosen_st_res, exp_plq_clean, m0_ext, m1_ext, need_bot = cached_pack
                                    else:
                                        if allow_expand_b and ch > avail_h_px and extra_bot_px > 0:
                                            # Anchor top of expanded plaque at or below existing plaque top edge so upper art is never occluded
                                            y_st = max(2, plq_y0_edge + r_exp)
                                        else:
                                            y_st = max(2, min(H_p - ch - 2, int(round(cy_plq - 0.5 * ch))))
                                        x_st = max(2, min(W_p - cw - 2, int(round((0.5 * W_p if (allow_expand_b and (cw / ppm_b) > avail_w_mm + 0.5) else cx_plq) - 0.5 * cw))))
                                        need_bot = max(0, (y_st + ch + r_exp + halo_ext_px + 2) - H_p)
                                        if need_bot > 0 and not (allow_expand_b and need_bot <= extra_bot_px):
                                            st_cache_dc[eval_key] = None
                                            continue
                                        H_cur = H_p + need_bot
                                        cand_full = np.zeros((H_cur, W_p), dtype=bool)
                                        cand_full[y_st:y_st + ch, x_st:x_st + cw] = c_arr
                                        if need_bot > 0:
                                            plq_cur_p = np.pad(plq_mask_cur, ((0, need_bot), (0, 0)), mode="constant", constant_values=False)
                                            m0_p = np.pad(out_m[0] > 0, ((0, need_bot), (0, 0)), mode="constant", constant_values=False)
                                            m1_p = np.pad(out_m[1] > 0, ((0, need_bot), (0, 0)), mode="constant", constant_values=False)
                                            k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_exp + 1, 2 * r_exp + 1))
                                            exp_plq_check = plq_cur_p | (cv2.dilate(cand_full.astype(np.uint8), k_exp) > 0)
                                            exp_plq_check[:2, :] = False; exp_plq_check[-2:, :] = False
                                            exp_plq_check[:, :2] = False; exp_plq_check[:, -2:] = False
                                            exp_plq_clean = _keep_largest_cc(_fast_fill_dc(exp_plq_check))
                                            clip_p = m0_p | _smooth_dilate(exp_plq_clean, 2.0 * ppm_b)
                                            clip_p[-1:, :] = False
                                            m1_ext = _keep_largest_cc(_fast_fill_dc(m1_p | exp_plq_clean)) if has_m1_sup else m1_p
                                            m0_ext = _keep_largest_cc(_fast_fill_dc(clip_p | (m1_ext if has_m1_sup else exp_plq_clean)))
                                        else:
                                            exp_plq_check = plq_mask_cur
                                            m0_ext = None
                                            m1_ext = None
                                            clip_p = plq_sup
                                            if not exp_plq_check[cand_full].all() or float(edt_plq_mm[cand_full].min()) < req_border_b:
                                                if not allow_expand_b:
                                                    st_cache_dc[eval_key] = None
                                                    continue
                                                k_exp = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_exp + 1, 2 * r_exp + 1))
                                                exp_plq_check = plq_mask_cur | (cv2.dilate(cand_full.astype(np.uint8), k_exp) > 0)
                                                exp_plq_check[:2, :] = False; exp_plq_check[-2:, :] = False
                                                exp_plq_check[:, :2] = False; exp_plq_check[:, -2:] = False
                                                if not exp_plq_check[cand_full].all():
                                                    st_cache_dc[eval_key] = None
                                                    continue
                                                if float((_fast_edt_dc(exp_plq_check) / ppm_b)[cand_full].min()) < req_border_b - 0.10:
                                                    st_cache_dc[eval_key] = None
                                                    continue
                                                exp_plq_clean = _keep_largest_cc(_fast_fill_dc(exp_plq_check))
                                                if bool((exp_plq_clean & ~plq_sup).any()):
                                                    clip_p = (out_m[0] > 0) | _smooth_dilate(exp_plq_clean, 1.8 * ppm_b)
                                                    clip_p[:1, :] = False; clip_p[-1:, :] = False
                                                    clip_p[:, :1] = False; clip_p[:, -1:] = False
                                                    m0_ext = _keep_largest_cc(_fast_fill_dc(clip_p))
                                                    if has_m1_sup:
                                                        m1_ext = _keep_largest_cc(_fast_fill_dc((out_m[1] > 0) | exp_plq_clean))
                                            else:
                                                exp_plq_clean = _keep_largest_cc(_fast_fill_dc(exp_plq_check))
                                        st_cand_ok: Optional[Dict[str, Any]] = None
                                        if use_applique:
                                            eff_app_cand_neck = (
                                                max(float(GLITTER_MIN_PEEL_NECK_MM), 1.35) * scale_h
                                                if is_glitter_text
                                                else round(1.16 * scale_h, 2)
                                            )
                                            cand_app_chk = _fill_subkerf_aa_holes(cand_full & exp_plq_clean, ppm_b, max_speck_mm2=0.30)
                                            if not validate_cuttable_glyph_mask(
                                                cand_app_chk,
                                                ppm_b,
                                                min_neck_mm=eff_app_cand_neck,
                                                min_max_w_mm=1.80,
                                                min_area_mm2=10.0,
                                                min_comp_area_mm2=1.05,
                                            ):
                                                reinf_app_chk = reinforce_glyph_pinches(
                                                    cand_app_chk, ppm_b, min_neck_mm=eff_app_cand_neck, clip_mask=exp_plq_clean
                                                )
                                                min_app_post = float(GLITTER_MIN_PEEL_NECK_MM) if is_glitter_text else 1.02
                                                if not validate_cuttable_glyph_mask(
                                                    reinf_app_chk,
                                                    ppm_b,
                                                    min_neck_mm=min_app_post,
                                                    min_max_w_mm=1.80,
                                                    min_area_mm2=10.0,
                                                    min_comp_area_mm2=1.05,
                                                ):
                                                    st_cache_dc[eval_key] = None
                                                    continue
                                                cand_full = reinf_app_chk
                                        else:
                                            st_cand = build_stencil_plaque_layer(
                                                exp_plq_clean,
                                                cand_full,
                                                ppm_b,
                                                bridge_w_mm=eff_bridge_mm,
                                                min_border_mm=req_border_b,
                                                min_web_mm=eff_web_mm,
                                                clip_mask=clip_p,
                                                paper_finish=top_finish,
                                                font_style=f_cand,
                                            )
                                            if not validate_stencil_plaque_mask(
                                                st_cand["stencil_fg_mask"],
                                                ppm_b,
                                                min_web_mm=(
                                                    (max(1.38, float(GLITTER_MIN_PEEL_NECK_MM)) if is_last_fallback_b else max(1.45, float(GLITTER_MIN_PEEL_NECK_MM)))
                                                    if is_glitter_text
                                                    else 1.06
                                                ),
                                                min_aperture_mm2=2.85 if (is_last_fallback_b and is_glitter_text) else 3.05,
                                                min_sliver_mm=0.76 if (is_last_fallback_b and is_glitter_text) else 0.80,
                                                min_expected_apertures=int(st_cand["expected_text_apertures"]),
                                                allow_raster_dust=bool(is_last_fallback_b and is_glitter_text),
                                            ):
                                                st_cache_dc[eval_key] = None
                                                continue
                                            st_cand_ok = st_cand
                                        st_cache_dc[eval_key] = (cand_full, st_cand_ok, exp_plq_clean, m0_ext, m1_ext, need_bot)
                                        chosen_st_res = st_cand_ok

                                    if need_bot > 0:
                                        out_m = [
                                            np.pad(m_i, ((0, need_bot), (0, 0)), mode="constant", constant_values=False)
                                            for m_i in out_m
                                        ]
                                        if m0_ext is not None:
                                            out_m[0] = m0_ext
                                        if m1_ext is not None:
                                            out_m[1] = m1_ext
                                        res["target_h_mm"] = round(float(H_cur) / ppm_b, 2)
                                    else:
                                        if m0_ext is not None:
                                            out_m[0] = m0_ext
                                        if m1_ext is not None:
                                            out_m[1] = m1_ext
                                    chosen_letters_mask = cand_full
                                    chosen_font_style = f_cand
                                    out_m[plq_idx_raw] = exp_plq_clean
                                    break
                                if chosen_letters_mask is not None:
                                    break
                            if chosen_letters_mask is not None:
                                break
                        if chosen_letters_mask is not None:
                            break
                    if chosen_letters_mask is not None:
                        break
        eff_font = chosen_font_style
        raw_letters_m = chosen_letters_mask if chosen_letters_mask is not None else out_m[txt_idx_raw]

        if use_applique:
            eff_app_neck = max(float(GLITTER_MIN_PEEL_NECK_MM), 1.35) * scale_h if is_glitter_text else round(1.16 * scale_h, 2)
            min_peel_neck_mm_out = float(eff_app_neck)
            app_letters = _fill_subkerf_aa_holes((raw_letters_m > 0) & (out_m[plq_idx_raw] > 0), ppm_b, max_speck_mm2=0.30)
            if not validate_cuttable_glyph_mask(
                app_letters, ppm_b, min_neck_mm=eff_app_neck, min_max_w_mm=1.80, min_area_mm2=10.0, min_comp_area_mm2=1.05
            ):
                reinf_app = reinforce_glyph_pinches(app_letters, ppm_b, min_neck_mm=eff_app_neck, clip_mask=out_m[plq_idx_raw])
                n_h0_app, min_a0_app, _ = measure_raw_counter_holes(app_letters, ppm_b)
                n_h1_app, min_a1_app, _ = measure_raw_counter_holes(reinf_app, ppm_b)
                if n_h1_app >= n_h0_app and (min_a0_app <= 0.0 or min_a1_app >= max(1.35, 0.80 * min_a0_app)):
                    app_letters = reinf_app
            out_m[txt_idx_raw] = _fill_subkerf_aa_holes(app_letters, ppm_b, max_speck_mm2=0.30)
            expected_outer_cc = int(cv2.connectedComponents(app_letters.astype(np.uint8), connectivity=8)[0] - 1)
            expected_apertures = _count_real_interior_holes(app_letters, ppm_b, min_hole_mm2=1.0)
            out_b[txt_idx_raw] = "FLAT_GLUE"
            guide_hex = PLACEMENT_GUIDE_HEX.upper()
            out_p = [
                p
                for p in out_p
                if not (int(p.get("host_layer_idx", -1)) == plq_idx_raw and str(p.get("color", "")).upper() == guide_hex)
            ]
            if enable_pen_accents:
                out_p.extend(extract_placement_guide_polylines(app_letters, ppm_b, host_layer_idx=plq_idx_raw))
        else:
            min_peel_neck_mm_out = float(eff_web_mm)
            if chosen_st_res is not None:
                st_res = chosen_st_res
            else:
                st_res = build_stencil_plaque_layer(
                    out_m[plq_idx_raw],
                    raw_letters_m,
                    ppm_b,
                    bridge_w_mm=eff_bridge_mm,
                    min_border_mm=eff_border_mm,
                    min_web_mm=eff_web_mm,
                    clip_mask=out_m[0],
                    paper_finish=top_finish,
                    font_style=eff_font,
                )
                if not validate_stencil_plaque_mask(
                    st_res["stencil_fg_mask"],
                    ppm_b,
                    min_web_mm=max(1.38, float(GLITTER_MIN_PEEL_NECK_MM)) if is_glitter_text else 1.04,
                    min_aperture_mm2=2.85,
                    min_sliver_mm=0.76,
                    min_expected_apertures=int(st_res["expected_text_apertures"]),
                    allow_raster_dust=True,
                ):
                    raise ValueError(
                        "Custom banner text is too long or fine to cut cleanly as a single-piece stencil plaque "
                        "at this craft size and finish. Shorten the text or choose a larger size preset."
                    )
            out_m[plq_idx_raw] = st_res["plaque_bg_mask"]
            out_m[txt_idx_raw] = st_res["stencil_fg_mask"]
            expected_apertures = int(st_res["expected_text_apertures"])
            expected_outer_cc = 1
            out_b[txt_idx_raw] = "FLAT_GLUE"
            # Single-piece stencil plaque aligns edge-to-edge without loose-letter glue guides
            guide_hex = PLACEMENT_GUIDE_HEX.upper()
            out_p = [
                p
                for p in out_p
                if not (int(p.get("host_layer_idx", -1)) == plq_idx_raw and str(p.get("color", "")).upper() == guide_hex)
            ]
        out_m, out_p = _ensure_welded_banner_cuttable(
            out_m, out_p, ppm_b, force_check=True, min_neck_mm=min_peel_neck_mm_out
        )
        if not use_applique:
            expected_apertures = int(
                cv2.connectedComponents((binary_fill_holes(out_m[txt_idx_raw]) & (~out_m[txt_idx_raw])).astype(np.uint8), connectivity=8)[0] - 1
            )

    # Drop any small (< 140 mm^2) interior scrap layer that ends up >=75% buried behind the welded banner plaque
    # (exempting active amodal_completed base/subpart layers).
    kept_indices_out = list(range(len(out_m)))
    if pinned >= 2 and len(out_m) > pinned + 2:
        plaque_mask = out_m[-pinned] > 0
        pen_hosts = {int(p["host_layer_idx"]) for p in out_p}
        amodal_prot_set = {int(idx) for idx in (amodal_protected_indices or ())}
        keep = [0, 1]
        for i in range(2, len(out_m) - pinned):
            if i in pen_hosts or i in amodal_prot_set:
                keep.append(i)
                continue
            area_mm2 = float(out_m[i].sum()) / max(ppm_b * ppm_b, 1e-6)
            buried_frac = float((out_m[i] & plaque_mask).sum()) / max(1.0, float(out_m[i].sum()))
            if area_mm2 < 140.0 and buried_frac >= 0.72:
                continue
            keep.append(i)
        keep.extend(range(len(out_m) - pinned, len(out_m)))
        if len(keep) < len(out_m):
            kept_indices_out = list(keep)
            idx_map = {old: new for new, old in enumerate(keep)}
            out_m = [out_m[i] for i in keep]
            out_c = [out_c[i] for i in keep]
            out_b = [out_b[i] for i in keep]
            remapped_p = []
            for p in out_p:
                h = int(p["host_layer_idx"])
                if h in idx_map:
                    pc = dict(p)
                    pc["host_layer_idx"] = idx_map[h]
                    remapped_p.append(pc)
            out_p = remapped_p

    text_idx = len(out_m) - 1 if out_m else -1
    if text_idx >= 0 and ppm_b > 0.0:
        H_f, W_f = out_m[text_idx].shape[:2]
        letters_d_pt, letters_rings_mm, _ = _vectorize_cut_letters_16ppm(
            out_m[text_idx], float(W_f) / ppm_b, float(H_f) / ppm_b, ppm_b, min_neck_mm=min_peel_neck_mm_out
        )
    text_style_val = "loose_letters" if use_applique else "stencil_cutout"
    text_layer_name = (
        f"L{text_idx:02d}_FlatGlue_Banner_Text"
        if use_applique
        else f"L{text_idx:02d}_FlatGlue_Banner_Stencil_Text"
    ) if text_idx >= 0 else ""
    res["masks"] = out_m
    res["colors"] = out_c
    res["bondings"] = out_b
    res["pen_draw_paths"] = out_p
    res["banner_layers_pinned"] = pinned
    res["shift_dx_px"] = int(shift_dx_px)
    res["shift_dy_px"] = int(shift_dy_px)
    res["text_style"] = text_style_val
    res["font_style"] = eff_font
    res["lettering_mode"] = eff_lettering_mode
    res["plaque_layer_idx"] = text_idx - 1 if text_idx >= 1 else -1
    res["text_layer_idx"] = text_idx
    res["text_layer_name"] = text_layer_name
    res["text_piece_count"] = int(expected_outer_cc) if text_idx >= 0 else 0
    res["expected_text_outer_cc"] = int(expected_outer_cc) if text_idx >= 0 else 0
    res["expected_text_apertures"] = expected_apertures
    res["expected_text_holes"] = expected_apertures
    res["letters_d_pt"] = letters_d_pt
    res["letters_rings_mm"] = letters_rings_mm
    res["plaque_paper_finish"] = top_finish
    res["min_peel_neck_mm"] = float(min_peel_neck_mm_out)
    res["kept_indices"] = kept_indices_out
    return res


def synthesize_hybrid_planes(
    img_rgb: np.ndarray,
    adapted_rgb: Optional[np.ndarray],
    adaptation_plan: Optional[Dict[str, Any]],
    spec: Any,
    target_w_mm: float,
    target_h_mm: float,
    ppm: float = 5.0,
    peeler_result: Optional[Dict[str, Any]] = None,
    style_profile: Optional[str] = None,
    zone_foam_mm: Optional[float] = None,
) -> Dict[str, Any]:
    """Synthesize hybrid interior planes combining 16-ppm SDF silhouettes, multi-layer backed windows, and analytical mm CSG."""
    if style_profile is not None and hasattr(spec, "style_profile"):
        spec = replace(spec, style_profile=str(style_profile or "classic"))
    if zone_foam_mm is not None and hasattr(spec, "zone_foam_mm"):
        spec = replace(spec, zone_foam_mm=float(zone_foam_mm))
    mode = str(getattr(spec, "mode", "") or "")
    raw_custom_text = str(getattr(spec, "custom_text", None) or "").strip()
    wants_shadowbox_plaque = mode == "shadowbox_framed" and bool(raw_custom_text)
    if wants_shadowbox_plaque:
        # Reserve 2 interior slots cleanly inside max_layers for our cut-only greeting plaque + cut letters,
        # and suppress vendor/py's legacy joy_pen typography_plaque so enable_pen_accents=False keeps pen_layers == 0.
        int_budget = max(
            3,
            int(getattr(spec, "max_layers", 10))
            - total_layer_overhead(mode, getattr(spec, "frame_shape", None), raw_custom_text),
        )
        fr_only = total_layer_overhead(mode, getattr(spec, "frame_shape", None), None)
        hyb_spec = replace(spec, custom_text=None, max_layers=int_budget + fr_only)
    else:
        hyb_spec = spec

    hyb = synthesize_hybrid_interior_planes(
        img_rgb=img_rgb,
        adapted_rgb=adapted_rgb,
        adaptation_plan=adaptation_plan,
        spec=hyb_spec,
        target_w_mm=float(target_w_mm),
        target_h_mm=float(target_h_mm),
        ppm=float(ppm),
        peeler_result=peeler_result,
    )
    src_rgb = adapted_rgb if (isinstance(adapted_rgb, np.ndarray) and adapted_rgb.ndim == 3) else img_rgb
    is_framed = mode in ("shadowbox_framed", "photo_shadowbox")
    pad_mm = min(5.0, 0.15 * min(float(target_w_mm), float(target_h_mm))) if is_framed else 0.0
    pad_px = max(4, int(round(pad_mm * float(ppm)))) if is_framed else 0
    if (
        mode != "led_lightbox"
        and src_rgb is not None
        and len(hyb.get("masks") or []) >= 3
    ):
        punched_m, punched_log = punch_backed_windows_multi_layer(
            hyb["masks"],
            hyb.get("colors") or [],
            src_rgb,
            adaptation_plan,
            float(ppm),
            pad_px=pad_px,
            bondings=hyb.get("bondings"),
            multipiece_indices=hyb.get("multipiece_layer_indices"),
            true_aperture_bboxes_px=hyb.get("true_aperture_bboxes_px"),
            true_aperture_mask=hyb.get("true_aperture_mask"),
        )
        if punched_log:
            touched = {int(li) for entry in punched_log for li in entry.get("punched_layers", [])}
            hyb["masks"] = punched_m
            vec_d = list(hyb.get("vector_layer_paths_pt") or [])
            vec_r = list(hyb.get("vector_rings_mm") or [])
            for li in sorted(touched):
                if 0 <= li < len(punched_m):
                    art = condition_organic_silhouette_16ppm(
                        punched_m[li],
                        w_mm=float(target_w_mm),
                        h_mm=float(target_h_mm),
                        src_ppm=float(ppm),
                        target_ppm=16.0,
                        min_neck_mm=0.0,
                        anchor_to_bottom_or_frame=False,
                        allow_applique_islands=(li in set(hyb.get("multipiece_layer_indices") or ())),
                        fill_hex=(hyb["colors"][li] if li < len(hyb.get("colors") or []) else "#3B4A54"),
                        name=f"L{li:02d}_BackedWindow_Punched",
                    )
                    if li < len(vec_d):
                        vec_d[li] = str(art.get("d_pt") or "")
                    if li < len(vec_r):
                        vec_r[li] = list(art.get("rings_mm") or [])
            if vec_d:
                hyb["vector_layer_paths_pt"] = vec_d
            if vec_r:
                hyb["vector_rings_mm"] = vec_r

    if wants_shadowbox_plaque and hyb.get("masks"):
        b_res = _weld_shadowbox_banner(
            list(hyb["masks"]),
            list(hyb.get("colors") or []),
            list(hyb.get("bondings") or []),
            float(ppm),
            float(target_w_mm),
            float(target_h_mm),
            raw_custom_text,
            pad_px=pad_px,
            frame_shape=getattr(spec, "frame_shape", None),
            enable_pen_accents=bool(getattr(spec, "enable_pen_accents", False)),
            custom_palette=getattr(spec, "custom_palette", None),
            palette_locked=bool(getattr(spec, "palette_locked", False)),
            font_style=str(getattr(spec, "font_style", "auto") or "auto"),
            lettering_mode=str(getattr(spec, "lettering_mode", "stencil_cutout") or "stencil_cutout"),
            allow_multipiece_applique=bool(getattr(spec, "allow_multipiece_applique", False)),
            palette_finishes=getattr(spec, "palette_finishes", None),
            prompt=str(getattr(spec, "prompt", "") or ""),
            style_profile=str(getattr(spec, "style_profile", "classic") or "classic"),
        )
        hyb["masks"] = b_res["masks"]
        hyb["colors"] = b_res["colors"]
        hyb["bondings"] = b_res["bondings"]
        is_contour_hyb = str(getattr(spec, "style_profile", "classic") or "classic").strip().lower() == "contour_relief"
        plq_ssb = "FOAM_SPACER" if str(b_res["bondings"][-2]).upper() == "FOAM_TAPE" else ("ADHESIVE_SHEET" if is_contour_hyb else "FLAT_GLUE")
        txt_ssb = "ADHESIVE_SHEET" if is_contour_hyb else "FLAT_GLUE"
        for lm_key in ("layer_metadata", "layer_meta"):
            if isinstance(hyb.get(lm_key), list) and len(hyb[lm_key]) + 2 == len(b_res["masks"]):
                lm_ext = list(hyb[lm_key])
                for add_i, add_ssb in enumerate((plq_ssb, txt_ssb)):
                    li_add = len(lm_ext)
                    fin_add = _resolve_hex_finish(b_res["colors"][li_add], getattr(spec, "palette_finishes", None))
                    lm_ext.append({
                        "layer_idx": li_add,
                        "role": "greeting_plaque" if add_i == 0 else "greeting_stencil_text",
                        "sub_stack_bonding": add_ssb,
                        "paper_finish": fin_add,
                        "layer_thickness_mm": 0.34 if fin_add == "glitter" else 0.28,
                    })
                hyb[lm_key] = lm_ext
        if isinstance(hyb.get("sub_stack_bondings"), list) and len(hyb["sub_stack_bondings"]) + 2 == len(b_res["masks"]):
            hyb["sub_stack_bondings"] = list(hyb["sub_stack_bondings"]) + [plq_ssb, txt_ssb]
        if b_res.get("pen_draw_paths"):
            hyb["pen_draw_paths"] = list(hyb.get("pen_draw_paths") or []) + list(b_res["pen_draw_paths"])
        vec_d = list(hyb.get("vector_layer_paths_pt") or [""] * (len(b_res["masks"]) - 2))
        vec_r = list(hyb.get("vector_rings_mm") or [[] for _ in range(len(b_res["masks"]) - 2)])
        vec_d.extend([str(b_res.get("plaque_d_pt") or ""), str(b_res.get("letters_d_pt") or "")])
        vec_r.extend([list(b_res.get("plaque_rings_mm") or []), list(b_res.get("letters_rings_mm") or [])])
        hyb["vector_layer_paths_pt"] = vec_d
        hyb["vector_rings_mm"] = vec_r
        text_idx = int(b_res["text_layer_idx"])
        text_cc = int(b_res["text_piece_count"])
        hyb["banner_layers_pinned"] = int(b_res.get("banner_layers_pinned", 2))
        hyb["text_style"] = str(b_res.get("text_style") or "stencil_cutout")
        hyb["font_style"] = str(b_res.get("font_style") or "auto")
        hyb["lettering_mode"] = str(b_res.get("lettering_mode") or "stencil_cutout")
        hyb["text_layer_idx"] = text_idx
        hyb["plaque_layer_idx"] = int(b_res.get("plaque_layer_idx", text_idx - 1))
        hyb["text_layer_name"] = str(b_res.get("text_layer_name") or f"L{text_idx:02d}_FlatGlue_Greeting_Stencil_Text")
        hyb["expected_text_outer_cc"] = int(b_res.get("expected_text_outer_cc", text_cc))
        hyb["expected_text_apertures"] = int(b_res.get("expected_text_apertures", b_res.get("expected_text_holes", 0)))
        hyb["expected_text_holes"] = int(b_res.get("expected_text_holes", hyb["expected_text_apertures"]))
        if isinstance(hyb.get("layer_names"), list):
            ln_list = list(hyb["layer_names"])
            while len(ln_list) < len(b_res["masks"]):
                ln_list.append("")
            plq_i = int(b_res.get("plaque_layer_idx", text_idx - 1))
            if 0 <= plq_i < len(ln_list):
                ln_list[plq_i] = f"L{plq_i:02d}_Greeting_Plaque"
            if 0 <= text_idx < len(ln_list):
                ln_list[text_idx] = hyb["text_layer_name"]
            hyb["layer_names"] = ln_list
        if text_cc > 1 or hyb["text_style"] == "loose_letters":
            mp_idxs = sorted(set(list(hyb.get("multipiece_layer_indices") or []) + [text_idx]))
            hyb["multipiece_layer_indices"] = mp_idxs
            mp_layers = list(hyb.get("multipiece_layers") or [])
            mp_layers.append({
                "layer_idx": text_idx,
                "name": hyb["text_layer_name"],
                "role": "custom_text_greeting_letters",
                "swatch_hex": b_res["colors"][text_idx],
                "bonding": "FLAT_GLUE",
                "piece_count": text_cc,
                "expected_text_outer_cc": hyb["expected_text_outer_cc"],
                "expected_text_holes": hyb["expected_text_holes"],
                "is_multipiece_applique": True,
            })
            hyb["multipiece_layers"] = mp_layers
    else:
        hyb["banner_layers_pinned"] = int(hyb.get("banner_layers_pinned") or 0)
    return hyb


def punch_hybrid_pinholes(
    planes: Sequence[Dict[str, Any]],
    pin_centers_mm: Sequence[Tuple[float, float]],
    w_mm: float,
    h_mm: float,
    hole_d_mm: float = 1.8,
    ppm: float = 5.0,
) -> List[Dict[str, Any]]:
    """Punch analytical opposite-winding registration pinholes into hybrid planes."""
    return punch_registration_pinholes_in_planes(
        planes, pin_centers_mm, w_mm=float(w_mm), h_mm=float(h_mm), hole_d_mm=float(hole_d_mm), ppm=float(ppm)
    )


def mask_to_cubic_d_pt(
    mask_bool: np.ndarray,
    w_mm: float,
    h_mm: float,
    ppm: float = 5.0,
    fill_hex: str = "#EFE3C8",
    min_neck_mm: float = 0.0,
    is_text_layer: bool = False,
) -> str:
    """Convert a binary layer mask into a smooth, corner-preserving 16-ppm SDF cubic Bezier SVG d string (pt)."""
    m_b = np.asarray(mask_bool, dtype=bool)
    if not m_b.any():
        return ""
    if is_text_layer:
        # Always vectorize stencil-window & loose-letter text layers via 16-ppm cut-letter path
        # (never fall through to 6.0 mm^2 organic island pruner or 3.0 mm^2 confetti hole filter!)
        d_let, _, _ = _vectorize_cut_letters_16ppm(m_b, float(w_mm), float(h_mm), float(ppm))
        return d_let

    # Heuristic guard for BOTH 1-piece stencil-cutout plaques AND multi-piece cut-letter masks when is_text_layer=False
    if float(min_neck_mm) <= 0.0:
        ppm_f = max(float(ppm), 1e-6)
        p2 = ppm_f * ppm_f
        n_cc_all, _, st_cc, _ = cv2.connectedComponentsWithStats(m_b.astype(np.uint8), connectivity=8)
        n_cc = n_cc_all - 1
        expected_real_holes = _count_real_interior_holes(m_b, ppm_f, min_hole_mm2=1.15)
        wraps_frame_edges = bool(m_b[0, :].any() and m_b[:, 0].any() and m_b[:, -1].any())
        if n_cc == 1 and (not wraps_frame_edges) and expected_real_holes >= 2:
            # Detect compact 1-piece stencil-window plaque (multiple letter/punctuation apertures inside plaque < 35% canvas;
            # never match frame-anchored artwork layers carrying 4 corner registration pinholes!).
            canvas_frac = float(m_b.sum()) / float(max(1, m_b.size))
            holes_m = binary_fill_holes(m_b) & (~m_b)
            n_hm, _, st_hm, _ = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=8)
            h_areas = [float(st_hm[k, cv2.CC_STAT_AREA]) / p2 for k in range(1, n_hm) if (float(st_hm[k, cv2.CC_STAT_AREA]) / p2) >= 1.15]
            if canvas_frac <= 0.40 and h_areas and max(h_areas) <= 220.0 and any(a < 45.0 for a in h_areas):
                d_st, _, _ = _vectorize_cut_letters_16ppm(m_b, float(w_mm), float(h_mm), ppm_f)
                if d_st:
                    n_out_d, n_hol_d = _count_cubic_outer_and_holes(d_st)
                    if n_out_d == 1 and n_hol_d >= expected_real_holes:
                        return d_st
        elif n_cc >= 2:
            comp_areas = [float(st_cc[lbl, cv2.CC_STAT_AREA]) / p2 for lbl in range(1, n_cc_all)]
            expected_outer = sum(1 for a in comp_areas if a >= 1.15)
            has_small_punct_or_letter = any(1.15 <= a < 6.5 for a in comp_areas)
            med_area = float(np.median(comp_areas)) if comp_areas else 999.0
            looks_like_cut_letters = (
                expected_real_holes > 0
                or has_small_punct_or_letter
                or (n_cc >= 3 and med_area < 250.0)
            )
            if looks_like_cut_letters:
                d_let, _, _ = _vectorize_cut_letters_16ppm(m_b, float(w_mm), float(h_mm), ppm_f)
                if d_let:
                    n_out_d, n_hol_d = _count_cubic_outer_and_holes(d_let)
                    if n_out_d == expected_outer and n_hol_d >= expected_real_holes:
                        return d_let
    art = condition_organic_silhouette_16ppm(
        m_b,
        w_mm=float(w_mm),
        h_mm=float(h_mm),
        src_ppm=float(ppm),
        target_ppm=16.0,
        min_neck_mm=float(min_neck_mm),
        anchor_to_bottom_or_frame=False,
        allow_applique_islands=True,
        fill_hex=fill_hex,
    )
    return str(art.get("d_pt") or "")
