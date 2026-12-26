"""Compile cardstock layer masks and pen strokes to opposite-winding 1:1 Joy Xtra SVGs."""
from __future__ import annotations

import math
import re

import cv2
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

from contracts import (
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    MM_PER_PT,
    PT_PER_MM,
    snap_to_joy_xtra_pen_hex,
)
from .audit_manufacturing_v7 import IDENTITY_MAT
from .cardstock_r13_core import (
    _ensure_distinct_layer_hexes,
    orient_geom_opposite_winding,
    verify_opposite_winding,
)
from .r19_core import fit_ring_to_spline_d_v3, geom_to_opposite_winding_spline_d_v3
from .svg_drag_blade_hardener import reorder_svg_path_d_topological


CRICUT_SVG_NS = "http://developer.cricut.com/schemas/svg/v1"
DEFAULT_JOY_PEN_WIDTH_MM = 0.40
DEFAULT_JOY_PEN_STROKE_PT_STR = JOY_XTRA_FINE_PEN_WIDTH_PT
_MONO_LED_FRONT_RGB = (155, 128, 86)  # #9B8056 warm parchment/sepia front depth tone
_MONO_HAIRLINE_STROKE_HEX = "#9C8E75"
_MONO_HAIRLINE_STROKE_WIDTH = "0.45"


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    """Parse '#RRGGBB' (or '#RGB') into an (R, G, B) integer tuple."""
    h = str(hex_str).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (250, 247, 240)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (250, 247, 240)


def _monochrome_depth_ramp(base_hex: str, count: int) -> list[str]:
    """Build a back-to-front backlit depth fill ramp from base_hex (L00) to #9B8056 (front)."""
    base_norm = "#" + str(base_hex).lstrip("#").upper()
    if count <= 1:
        return [base_norm]
    r0, g0, b0 = _hex_to_rgb(base_norm)
    luma = 0.2126 * r0 + 0.7152 * g0 + 0.0722 * b0
    r1, g1, b1 = _MONO_LED_FRONT_RGB if luma >= 140.0 else (218, 206, 184)
    denom = float(count - 1)
    out = []
    for idx in range(count):
        t = idx / denom
        r = int(round(r0 + (r1 - r0) * t))
        g = int(round(g0 + (g1 - g0) * t))
        b = int(round(b0 + (b1 - b0) * t))
        out.append(f"#{r:02X}{g:02X}{b:02X}")
    return out


def _joy_xtra_fit_normal(w_mm: float, h_mm: float) -> int:
    """Return how many non-rotated sheets of size (w_mm, h_mm) fit on one 8.5x11 Joy Xtra mat."""
    gap = 3.0
    w = max(1.0, float(w_mm))
    h = max(1.0, float(h_mm))
    fit = int((JOY_XTRA_MAX_W_MM + gap) // (w + gap)) * int((JOY_XTRA_MAX_H_MM + gap) // (h + gap))
    return max(1, fit)


def _cricut_attr_val(val: str) -> str:
    """Wrap a native Cricut SVG attribute string in single quotes as required by CriCanvas.wasm."""
    clean = (
        str(val)
        .replace("'", "")
        .replace('"', "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )
    return f"'{clean}'"


def _format_pen_stroke_width(w_mm: float = DEFAULT_JOY_PEN_WIDTH_MM, pt_per_mm: float = PT_PER_MM) -> str:
    """Always emit exact IEEE-754 Joy Xtra 0.40 mm Fine-Point Pen width (1.1338582677165354pt)."""
    del w_mm, pt_per_mm
    return JOY_XTRA_FINE_PEN_WIDTH_PT


def _parse_pen_width_mm(pgrp) -> float:
    """Lock all Joy Xtra Draw/Pen paths strictly to 0.40 mm Fine-Point Pen nib width."""
    del pgrp
    return DEFAULT_JOY_PEN_WIDTH_MM


def _ensure_inner_holes_before_outer_d(d_str: str) -> str:
    """Reorder compound SVG path subpaths topologically so every interior hole/island precedes its enclosing shell."""
    return reorder_svg_path_d_topological(d_str, mat=IDENTITY_MAT)


def _build_pen_group_xml_with_widths(
    base_id,
    cut_path_d,
    cut_hex,
    pen_subgroups,
    pt_per_mm=PT_PER_MM,
    cut_stroke_attrs: str = "",
):
    """Emit nested _PenGroup XML with native Cricut AttachedGraphic + Draw/Cut schema and physical width_mm."""
    group_id = f"{base_id}_PenGroup"
    cut_id = f"{base_id}_Cut"
    cut_hex_norm = "#" + str(cut_hex).lstrip("#").upper()
    lines = [
        f'  <g id="{group_id}" cricut:displayName="{_cricut_attr_val(group_id)}" '
        f'cricut:graphicContainerSubtypeName="{_cricut_attr_val("AttachedGraphic")}">',
        f'    <g id="{cut_id}" cricut:displayName="{_cricut_attr_val(cut_id)}">',
        f'      <path fill="{cut_hex_norm}"{cut_stroke_attrs} fill-rule="nonzero" d="{cut_path_d}" '
        f'cricut:layerName="{_cricut_attr_val(cut_id)}" '
        f'cricut:layerOutputType="{_cricut_attr_val("Cut")}" '
        f'cricut:originalOutputType="{_cricut_attr_val("Cut")}" '
        f'cricut:layerFillColorOriginal="{_cricut_attr_val(cut_hex_norm)}"/>',
        f'    </g>',
    ]
    merged_by_ink = {}
    for ink_hex, d_str, w_mm in pen_subgroups:
        ink_clean = ink_hex.lstrip("#").upper()
        if d_str and d_str.strip():
            sw_attr = _format_pen_stroke_width(w_mm, pt_per_mm=pt_per_mm)
            merged_by_ink.setdefault(ink_clean, {}).setdefault(sw_attr, []).append(d_str.strip())
    for ink_clean, by_width in merged_by_ink.items():
        pen_id = f"{base_id}_Pen_{ink_clean}"
        ink_hex_norm = f"#{ink_clean}"
        lines.append(
            f'    <g id="{pen_id}" cricut:displayName="{_cricut_attr_val(pen_id)}" '
            f'data-operation="draw" data-host-layer="{cut_id}">'
        )
        multi_w = len(by_width) > 1
        for w_idx, (sw_attr, d_parts) in enumerate(by_width.items(), start=1):
            d_merged = " ".join(d_parts)
            layer_lbl = f"{pen_id}_{w_idx}" if multi_w else pen_id
            lines.append(
                f'      <path fill="none" stroke="{ink_hex_norm}" stroke-width="{sw_attr}" '
                f'stroke-linecap="round" stroke-linejoin="round" d="{d_merged}" '
                f'cricut:layerName="{_cricut_attr_val(layer_lbl)}" '
                f'cricut:layerOutputType="{_cricut_attr_val("Draw")}" '
                f'cricut:originalOutputType="{_cricut_attr_val("Draw")}" '
                f'cricut:layerFillColorOriginal="{_cricut_attr_val(ink_hex_norm)}"/>'
            )
        lines.append("    </g>")
    lines.append("  </g>")
    return "\n".join(lines), list(merged_by_ink.keys())


def mask_to_shapely_pt_v6(mask_bool, px_per_mm, min_area_mm2=2.0, simplify_mm=0.0):
    """Restore exact pixel-cell polygon geometry in pt with opposite-winding hole orientation."""
    u8 = mask_bool.astype(np.uint8) * 255
    pad = np.pad(u8, 1, mode="constant", constant_values=0)
    contours, hierarchy = cv2.findContours(pad, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        return MultiPolygon([])
    hier = hierarchy[0]
    pt_per_px = PT_PER_MM / float(px_per_mm)
    half_px_pt = 0.5 * pt_per_px
    min_area_pt2 = min_area_mm2 * (PT_PER_MM ** 2)
    polys = []
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1:
            continue
        pts = (cnt[:, 0, :].astype(float) - 0.5) * pt_per_px
        if len(pts) < 2:
            continue
        holes = []
        child = hier[idx][2]
        while child != -1:
            hpts = (contours[child][:, 0, :].astype(float) - 0.5) * pt_per_px
            if len(hpts) >= 3:
                try:
                    hp = Polygon(hpts)
                    if not hp.is_valid:
                        hp = hp.buffer(0)
                    if not hp.is_empty and hp.area >= min_area_pt2 * 0.25:
                        holes.append(hpts)
                except Exception:
                    pass
            child = hier[child][0]
        try:
            if len(pts) >= 3:
                p = Polygon(pts, holes)
                if not p.is_valid:
                    p = p.buffer(0)
                if p.is_empty or p.area < 1e-6:
                    p = LineString(pts).buffer(half_px_pt, cap_style=3, join_style=2, mitre_limit=1.8)
                else:
                    p = p.buffer(half_px_pt, join_style=2, mitre_limit=1.8)
            else:
                p = LineString(pts).buffer(half_px_pt, cap_style=3, join_style=2, mitre_limit=1.8)
            if p.is_empty:
                continue
            if simplify_mm > 0:
                p = p.simplify(simplify_mm * PT_PER_MM, preserve_topology=True)
            # Filter EACH individual polygon component >= min_area_pt2 (never pass detached <2mm^2 crumbs via MultiPolygon!)
            parts = list(p.geoms) if p.geom_type == "MultiPolygon" else ([p] if p.geom_type == "Polygon" else [])
            for part in parts:
                if not part.is_empty and part.area >= min_area_pt2:
                    polys.append(part)
        except Exception:
            continue
    if not polys:
        return MultiPolygon([])
    geom = unary_union(polys)
    if geom.is_empty:
        return MultiPolygon([])
    final_parts = [
        g for g in (geom.geoms if geom.geom_type == "MultiPolygon" else [geom])
        if g.geom_type == "Polygon" and not g.is_empty and g.area >= min_area_pt2
    ]
    if not final_parts:
        return MultiPolygon([])
    geom = final_parts[0] if len(final_parts) == 1 else MultiPolygon(final_parts)
    return orient_geom_opposite_winding(geom)


def _scale_d_str(d_str: str, scale: float) -> str:
    """Scale numeric coordinates in an SVG path d string by a uniform factor."""
    if abs(scale - 1.0) <= 1e-6:
        return d_str
    tokens = re.findall(r"[MLHVCSQTAZmlhvcsqtaz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d_str)
    out = []
    for tok in tokens:
        if len(tok) == 1 and tok.isalpha():
            out.append(tok)
        else:
            out.append(f"{float(tok) * scale:.3f}")
    return " ".join(out)


def _rings_mm_to_shapely_pt(rings_mm, scale_pt_per_mm: float):
    """Build an opposite-winding Shapely Polygon/MultiPolygon in pt from millimeter exterior/hole rings."""
    if not rings_mm:
        return MultiPolygon([])
    polys = []
    for item in rings_mm:
        if isinstance(item, dict):
            ext_mm = item.get("exterior") or item.get("outer") or []
            holes_mm = item.get("holes") or item.get("interiors") or []
        else:
            ext_mm = item
            holes_mm = []
        if len(ext_mm) < 3:
            continue
        ext_pt = [(float(x) * scale_pt_per_mm, float(y) * scale_pt_per_mm) for x, y in ext_mm]
        h_pts = [
            [(float(x) * scale_pt_per_mm, float(y) * scale_pt_per_mm) for x, y in hr]
            for hr in holes_mm if len(hr) >= 3
        ]
        try:
            p = Polygon(ext_pt, h_pts)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area >= 0.25:
                polys.append(p)
        except Exception:
            continue
    if not polys:
        return MultiPolygon([])
    geom = unary_union(polys)
    if geom.is_empty:
        return MultiPolygon([])
    return orient_geom_opposite_winding(geom)


_TEXT_LAYER_TOKENS = (
    "bannertext",
    "greetingtext",
    "stencil",
    "text",
    "banner",
    "greeting",
    "letter",
    "typography",
)


def _is_text_or_multipiece_flatglue_layer(
    layer_idx: int,
    layer_name: str,
    bonding: str | None,
    mask_bool,
    text_layer_indices=None,
) -> bool:
    """Return True when layer is a stencil/cut-text layer or multi-piece flat-glued appliqué needing 1.0 mm^2 aperture survival."""
    if text_layer_indices and int(layer_idx) in {int(i) for i in text_layer_indices}:
        return True
    low = str(layer_name or "").lower()
    if any(tok in low for tok in _TEXT_LAYER_TOKENS):
        return True
    is_fg = (str(bonding or "").upper() == "FLAT_GLUE") or ("flatglue" in low)
    if is_fg and mask_bool is not None:
        m_u8 = (np.asarray(mask_bool) > 0).astype(np.uint8)
        n_cc = int(cv2.connectedComponents(m_u8, connectivity=8)[0] - 1)
        if n_cc >= 2:
            return True
        if n_cc == 1:
            # Also detect 1-piece stencil-cutout plaques (multiple letter apertures inside a single FLAT_GLUE sheet)
            contours, hierarchy = cv2.findContours(
                np.pad(m_u8 * 255, 1, mode="constant", constant_values=0),
                cv2.RETR_CCOMP,
                cv2.CHAIN_APPROX_SIMPLE,
            )
            if contours and hierarchy is not None:
                n_holes = sum(1 for h in hierarchy[0] if h[3] != -1)
                if n_holes >= 2:
                    return True
    return False


def _text_geom_to_opposite_winding_spline_d_v3(
    geom,
    max_err_pt=0.35,
    corner_deg=32.0,
    window_mm=0.70,
    presmooth_raster=True,
    verify_hausdorff=False,
    min_hole_mm2=1.0,
):
    """Compile text/greeting Shapely geometry preserving counter holes >= min_hole_mm2 (bypassing 3.0 mm^2 confetti filter)."""
    if geom is None or geom.is_empty:
        return "", 0, 0, 0, 0, 0.0
    geom_o = orient_geom_opposite_winding(geom)
    polys = [geom_o] if isinstance(geom_o, Polygon) else [g for g in geom_o.geoms if isinstance(g, Polygon)]
    polys = sorted((p for p in polys if not p.is_empty and p.area >= 0.25), key=lambda p: float(p.area))
    parts = []
    n_sub = n_cmds = n_c_tot = n_l_tot = 0
    worst_h = 0.0
    min_hole_pt2 = float(min_hole_mm2) * (PT_PER_MM ** 2)
    for p in polys:
        valid_interiors = []
        for interior in p.interiors:
            try:
                hp = Polygon(interior)
                if not hp.is_valid:
                    hp = hp.buffer(0)
                if hp.is_empty or float(hp.area) < min_hole_pt2:
                    continue
                c = hp.centroid
                valid_interiors.append((float(hp.area), float(c.x), float(c.y), interior))
            except Exception:
                continue
        valid_interiors.sort(key=lambda item: (item[0], item[1], item[2]))
        for _a, _cx, _cy, interior in valid_interiors:
            d_int, ci_tot, nci, nli, h_i = fit_ring_to_spline_d_v3(
                list(interior.coords),
                max_err_pt=max_err_pt,
                corner_deg=corner_deg,
                window_mm=min(float(window_mm), 0.45),
                presmooth_raster=presmooth_raster,
                verify_hausdorff=verify_hausdorff,
            )
            if d_int:
                parts.append(d_int)
                n_sub += 1
                n_cmds += ci_tot
                n_c_tot += nci
                n_l_tot += nli
                worst_h = max(worst_h, h_i)
        d_ext, ce_tot, nce, nle, h_e = fit_ring_to_spline_d_v3(
            list(p.exterior.coords),
            max_err_pt=max_err_pt,
            corner_deg=corner_deg,
            window_mm=window_mm,
            presmooth_raster=presmooth_raster,
            verify_hausdorff=verify_hausdorff,
        )
        if d_ext:
            parts.append(d_ext)
            n_sub += 1
            n_cmds += ce_tot
            n_c_tot += nce
            n_l_tot += nle
            worst_h = max(worst_h, h_e)
    return " ".join(parts), n_sub, n_cmds, n_c_tot, n_l_tot, worst_h


def compile_stack_to_svg_v8(
    layer_masks,
    colors_hex,
    layer_names,
    px_per_mm,
    out_svg_path,
    max_err_pt=0.35,
    corner_deg=32.0,
    window_mm=0.70,
    extra_cut_paths=None,
    pen_draw_paths=None,
    verify_hausdorff=False,
    pack_same_color_mats=True,
    bondings=None,
    run_vector_audit=False,
    vector_layer_paths_pt=None,
    vector_rings_mm=None,
    target_w_mm=None,
    target_h_mm=None,
    text_layer_indices=None,
    palette_locked: bool = False,
):
    """Compile physical cardstock stack to Cricut-ready SVG with paired Mode-B Pen groups."""
    del run_vector_audit
    if layer_masks:
        H, W = layer_masks[0].shape
        w_pt = (W / float(px_per_mm)) * PT_PER_MM
        h_pt = (H / float(px_per_mm)) * PT_PER_MM
    elif target_w_mm is not None and target_h_mm is not None:
        w_pt = float(target_w_mm) * PT_PER_MM
        h_pt = float(target_h_mm) * PT_PER_MM
    else:
        raise ValueError("compile_stack_to_svg_v8 requires non-empty layer_masks or target_w_mm/target_h_mm.")
    scale_fit = min(1.0, 560.0 / max(w_pt, 1e-6), 740.0 / max(h_pt, 1e-6))
    eff_ppm = float(px_per_mm) / scale_fit
    pt_per_px = PT_PER_MM / eff_ppm
    w_pt *= scale_fit
    h_pt *= scale_fit
    w_mm_out = w_pt * MM_PER_PT
    h_mm_out = h_pt * MM_PER_PT

    colors_out = ["#" + str(c).lstrip("#").upper() for c in colors_hex]
    if bondings and not palette_locked:
        cardstock_hexes = {"#" + str(c).lstrip("#").upper() for c, b in zip(colors_hex, bondings) if b != "ACETATE_GLUE"}
        for i, b in enumerate(bondings):
            if b == "ACETATE_GLUE" and i < len(colors_out) and colors_out[i] in cardstock_hexes:
                colors_out[i] = "#E8F4F9"

    pen_by_host = {}
    tot_pen_strokes = 0
    if pen_draw_paths:
        for pgrp in pen_draw_paths:
            hidx = pgrp.get("host_layer_idx", None)
            if hidx is None:
                continue
            raw_p_col = pgrp.get("color", "#000101").upper()
            _, p_col = snap_to_joy_xtra_pen_hex(raw_p_col)
            p_w_mm = _parse_pen_width_mm(pgrp)
            segs_d = []
            if pgrp.get("d_pt"):
                segs_d.append(_scale_d_str(str(pgrp["d_pt"]), scale_fit))
                tot_pen_strokes += 1
            elif pgrp.get("polylines_mm"):
                for pl in pgrp.get("polylines_mm", []):
                    if len(pl) < 2:
                        continue
                    pts_pt = [(float(x) * PT_PER_MM * scale_fit, float(y) * PT_PER_MM * scale_fit) for (x, y) in pl]
                    cmd_s = f"M {pts_pt[0][0]:.2f} {pts_pt[0][1]:.2f}"
                    for px_v, py_v in pts_pt[1:]:
                        cmd_s += f" L {px_v:.2f} {py_v:.2f}"
                    segs_d.append(cmd_s)
                    tot_pen_strokes += 1
            else:
                for pl in pgrp.get("polylines_px", []):
                    if len(pl) < 2:
                        continue
                    pts_pt = [(float(x) * pt_per_px, float(y) * pt_per_px) for (x, y) in pl]
                    cmd_s = f"M {pts_pt[0][0]:.2f} {pts_pt[0][1]:.2f}"
                    for px_v, py_v in pts_pt[1:]:
                        cmd_s += f" L {px_v:.2f} {py_v:.2f}"
                    segs_d.append(cmd_s)
                    tot_pen_strokes += 1
            if segs_d:
                pen_by_host.setdefault(int(hidx), []).append((p_col, " ".join(segs_d), p_w_mm))

    elems = []
    skip_draw_ids = []
    skip_acetate_ids = []
    skip_gusset_ids = []
    stats = {
        "layers_compiled": 0, "total_subpaths": 0, "total_cmds": 0,
        "total_C_cmds": 0, "total_L_cmds": 0, "c_cmd_pct": 0.0,
        "max_hausdorff_pt": 0.0, "max_hausdorff_mm": 0.0,
        "all_opposite_winding": True, "unique_fill_hexes": 0,
        "modeB_pen_strokes": tot_pen_strokes, "layer_details": [],
    }
    used_hexes = set()
    if layer_masks:
        n_layers = len(layer_masks)
    else:
        n_layers = max(
            len(vector_layer_paths_pt) if vector_layer_paths_pt else 0,
            len(vector_rings_mm) if vector_rings_mm else 0,
            len(colors_out),
        )
    compiled_entries = []
    for i in range(n_layers):
        col = colors_out[i] if i < len(colors_out) else (colors_out[-1] if colors_out else "#FAF7F0")
        name = layer_names[i] if (layer_names and i < len(layer_names)) else f"L{i:02d}"
        if isinstance(vector_layer_paths_pt, dict):
            vec_d = vector_layer_paths_pt.get(i, vector_layer_paths_pt.get(str(i)))
        else:
            vec_d = vector_layer_paths_pt[i] if (vector_layer_paths_pt and i < len(vector_layer_paths_pt)) else None
        if isinstance(vector_rings_mm, dict):
            vec_rings = vector_rings_mm.get(i, vector_rings_mm.get(str(i)))
        else:
            vec_rings = vector_rings_mm[i] if (vector_rings_mm and i < len(vector_rings_mm)) else None

        if isinstance(vec_d, dict) and vec_d.get("d"):
            d_str = _ensure_inner_holes_before_outer_d(_scale_d_str(str(vec_d["d"]), scale_fit))
            n_sub = int(vec_d.get("subpaths", max(1, d_str.count("M"))))
            n_c = int(vec_d.get("C_cmds", d_str.count("C")))
            n_l = int(vec_d.get("L_cmds", d_str.count("L")))
            n_cmd = int(vec_d.get("cmds", n_c + n_l))
            worst_h = 0.0
        elif isinstance(vec_d, str) and vec_d.strip():
            d_str = _ensure_inner_holes_before_outer_d(_scale_d_str(vec_d.strip(), scale_fit))
            n_sub = max(1, d_str.count("M") + d_str.count("m"))
            n_c = d_str.count("C") + d_str.count("c")
            n_l = d_str.count("L") + d_str.count("l")
            n_cmd = n_c + n_l
            worst_h = 0.0
        elif vec_rings:
            geom = _rings_mm_to_shapely_pt(vec_rings, PT_PER_MM * scale_fit)
            if geom.is_empty:
                continue
            if not verify_opposite_winding(geom):
                stats["all_opposite_winding"] = False
            d_str, n_sub, n_cmd, n_c, n_l, worst_h = geom_to_opposite_winding_spline_d_v3(
                geom,
                max_err_pt=max_err_pt,
                corner_deg=corner_deg,
                window_mm=window_mm,
                presmooth_raster=False,
                verify_hausdorff=verify_hausdorff,
            )
        else:
            if not layer_masks or i >= len(layer_masks):
                continue
            m = layer_masks[i]
            bond_i = bondings[i] if (bondings and i < len(bondings)) else None
            is_txt_i = _is_text_or_multipiece_flatglue_layer(
                i, name, bond_i, m, text_layer_indices=text_layer_indices
            )
            eff_min_area = 1.0 if is_txt_i else 2.0
            geom = mask_to_shapely_pt_v6(m, eff_ppm, min_area_mm2=eff_min_area, simplify_mm=0.05)
            if geom.is_empty:
                continue
            if not verify_opposite_winding(geom):
                stats["all_opposite_winding"] = False
            if is_txt_i:
                d_str, n_sub, n_cmd, n_c, n_l, worst_h = _text_geom_to_opposite_winding_spline_d_v3(
                    geom,
                    max_err_pt=max_err_pt,
                    corner_deg=corner_deg,
                    window_mm=window_mm,
                    presmooth_raster=True,
                    verify_hausdorff=verify_hausdorff,
                    min_hole_mm2=(1.35 if "stencil" in str(name).lower() else 1.05),
                )
            else:
                d_str, n_sub, n_cmd, n_c, n_l, worst_h = geom_to_opposite_winding_spline_d_v3(
                    geom,
                    max_err_pt=max_err_pt,
                    corner_deg=corner_deg,
                    window_mm=window_mm,
                    presmooth_raster=True,
                    verify_hausdorff=verify_hausdorff,
                )
        if not d_str:
            continue
        d_str = _ensure_inner_holes_before_outer_d(d_str)
        clean_body = re.sub(r"^L\d+_", "", name)
        safe_id = f"L{i:02d}_{''.join(c if c.isalnum() or c == '_' else '_' for c in clean_body)}"
        is_acet = bool(bondings and i < len(bondings) and bondings[i] == "ACETATE_GLUE")
        col_norm = "#" + str(col).lstrip("#").upper()
        compiled_entries.append({
            "layer_idx": i,
            "safe_id": safe_id,
            "col_norm": col_norm,
            "stroke_attrs": "",
            "d_str": d_str,
            "is_acet": is_acet,
            "n_sub": n_sub,
            "n_cmd": n_cmd,
            "n_c": n_c,
            "n_l": n_l,
            "worst_h": worst_h,
        })

    # Prevent blank solid-color SVG previews on monochrome stacks (e.g. LED lightboxes):
    # - fit_normal == 1 (5x7, 6x6, 8x8): backlit warm-ivory depth fill ramp (identical mat count, zero Draw ops)
    # - fit_normal > 1 (compact 4x4): keep uniform fill hex for multi-up mat packing + hairline preview stroke
    cut_indices = [k for k, entry in enumerate(compiled_entries) if not entry["is_acet"]]
    is_compact_mono = False
    if len(cut_indices) >= 2:
        cut_hexes = {compiled_entries[k]["col_norm"] for k in cut_indices}
        if len(cut_hexes) == 1:
            base_mono_hex = next(iter(cut_hexes))
            eff_w_mm = float(target_w_mm) if target_w_mm is not None else w_mm_out
            eff_h_mm = float(target_h_mm) if target_h_mm is not None else h_mm_out
            if _joy_xtra_fit_normal(eff_w_mm, eff_h_mm) == 1:
                if not palette_locked:
                    ramp = _monochrome_depth_ramp(base_mono_hex, len(cut_indices))
                    for pos, k in enumerate(cut_indices):
                        compiled_entries[k]["col_norm"] = ramp[pos]
            else:
                is_compact_mono = True
                hairline = f' stroke="{_MONO_HAIRLINE_STROKE_HEX}" stroke-width="{_MONO_HAIRLINE_STROKE_WIDTH}"'
                for k in cut_indices:
                    compiled_entries[k]["stroke_attrs"] = hairline

    if not palette_locked and not pack_same_color_mats and not is_compact_mono and cut_indices:
        distinct_cut = _ensure_distinct_layer_hexes([compiled_entries[k]["col_norm"] for k in cut_indices])
        for k, new_hex in zip(cut_indices, distinct_cut):
            compiled_entries[k]["col_norm"] = new_hex
        used_cut_hexes = set(distinct_cut)
        for entry in compiled_entries:
            if entry["is_acet"] and entry["col_norm"] in used_cut_hexes:
                acet_cand = "#E8F4F9"
                if acet_cand in used_cut_hexes:
                    acet_cand = _ensure_distinct_layer_hexes(list(used_cut_hexes) + [acet_cand])[-1]
                entry["col_norm"] = acet_cand
                used_cut_hexes.add(acet_cand)

    for entry in compiled_entries:
        i = entry["layer_idx"]
        safe_id = entry["safe_id"]
        col_norm = entry["col_norm"]
        stroke_attrs = entry["stroke_attrs"]
        d_str = entry["d_str"]
        is_acet = entry["is_acet"]
        used_hexes.add(col_norm)
        cut_cricut_attrs = (
            f'cricut:layerName="{_cricut_attr_val(safe_id)}" '
            f'cricut:layerOutputType="{_cricut_attr_val("Cut")}" '
            f'cricut:originalOutputType="{_cricut_attr_val("Cut")}" '
            f'cricut:layerFillColorOriginal="{_cricut_attr_val(col_norm)}"'
        )
        if is_acet:
            skip_acetate_ids.append(safe_id)
            elems.append(
                f'  <g id="{safe_id}" cricut:displayName="{_cricut_attr_val(safe_id)}">'
                f'<path fill="{col_norm}" fill-rule="nonzero" d="{d_str}" {cut_cricut_attrs}/></g>'
            )
        elif i in pen_by_host:
            pen_subs = pen_by_host[i]
            pen_xml, emitted_inks = _build_pen_group_xml_with_widths(
                safe_id, d_str, col_norm, pen_subs, pt_per_mm=PT_PER_MM, cut_stroke_attrs=stroke_attrs
            )
            elems.append(pen_xml)
            for ink_clean in emitted_inks:
                skip_draw_ids.append(f"{safe_id}_Pen_{ink_clean}")
        else:
            elems.append(
                f'  <g id="{safe_id}" cricut:displayName="{_cricut_attr_val(safe_id)}">'
                f'<path fill="{col_norm}"{stroke_attrs} fill-rule="nonzero" d="{d_str}" {cut_cricut_attrs}/></g>'
            )

        stats["layers_compiled"] += 1
        stats["total_subpaths"] += entry["n_sub"]
        stats["total_cmds"] += entry["n_cmd"]
        stats["total_C_cmds"] += entry["n_c"]
        stats["total_L_cmds"] += entry["n_l"]
        stats["max_hausdorff_pt"] = max(stats["max_hausdorff_pt"], entry["worst_h"])
        stats["layer_details"].append({
            "id": safe_id, "fill": col_norm, "subpaths": entry["n_sub"], "cmds": entry["n_cmd"],
            "C_cmds": entry["n_c"], "L_cmds": entry["n_l"], "max_hausdorff_pt": round(entry["worst_h"], 3),
        })

    if extra_cut_paths:
        next_idx = max((e["layer_idx"] for e in compiled_entries), default=-1) + 1
        for ep in extra_cut_paths:
            m_id = re.search(r'<g[^>]*\bid=(["\'])([^"\']+)\1', ep)
            raw_ep_id = m_id.group(2) if m_id else "ExtraCut"
            clean_body = re.sub(r"^L\d+_", "", raw_ep_id) or "ExtraCut"
            clean_body = "".join(c if c.isalnum() or c == "_" else "_" for c in clean_body)
            ep_id = f"L{next_idx:02d}_{clean_body}"
            next_idx += 1

            def _rewrite_g_tag(gm, _eid=ep_id):
                gtag = gm.group(0)
                if re.search(r'\bid=(["\'])[^"\']*\1', gtag):
                    gtag = re.sub(r'(\bid=)(["\'])[^"\']*\2', rf'\1"{_eid}"', gtag, count=1)
                else:
                    gtag = re.sub(r'^<g\b', f'<g id="{_eid}"', gtag, count=1)
                if "cricut:displayName" in gtag:
                    gtag = re.sub(
                        r'(\bcricut:displayName=)(["\'])[^"\']*\2',
                        rf'\1"{_cricut_attr_val(_eid)}"',
                        gtag,
                        count=1,
                    )
                else:
                    ins = len(gtag) - (2 if gtag.rstrip().endswith("/>") else 1)
                    gtag = gtag[:ins] + f' cricut:displayName="{_cricut_attr_val(_eid)}"' + gtag[ins:]
                return gtag

            ep = re.sub(r"<g\b[^>]*>", _rewrite_g_tag, ep, count=1)
            if "gusset" in ep_id.lower():
                skip_gusset_ids.append(ep_id)
            m_hex = re.search(r'fill="(#[0-9A-Fa-f]{6})"', ep)
            ep_hex = m_hex.group(1).upper() if m_hex else "#000000"
            if m_hex and not palette_locked and not pack_same_color_mats and not is_compact_mono and ep_hex in used_hexes:
                ep_hex = _ensure_distinct_layer_hexes(list(used_hexes) + [ep_hex])[-1]
                ep = re.sub(r'\bfill="#[0-9A-Fa-f]{6}"', f'fill="{ep_hex}"', ep, count=1)
                if "cricut:layerFillColorOriginal" in ep:
                    ep = re.sub(
                        r'(\bcricut:layerFillColorOriginal=)(["\'])[^"\']*\2',
                        rf'\1"{_cricut_attr_val(ep_hex)}"',
                        ep,
                        count=1,
                    )
            if m_hex:
                used_hexes.add(ep_hex)
            def _normalize_extra_path_d(pm):
                return f'd="{_ensure_inner_holes_before_outer_d(pm.group(1))}"'
            ep = re.sub(r'\bd="([^"]+)"', _normalize_extra_path_d, ep)
            if "cricut:layerName" in ep:
                ep = re.sub(
                    r'(\bcricut:layerName=)(["\'])[^"\']*\2',
                    rf'\1"{_cricut_attr_val(ep_id)}"',
                    ep,
                    count=1,
                )
            if "cricut:layerOutputType" not in ep:
                def _annot_extra_path(pm, _id=ep_id, _def_hex=ep_hex):
                    ptag = pm.group(0)
                    if "cricut:layerOutputType" in ptag:
                        return ptag
                    fm = re.search(r'\bfill="(#[0-9A-Fa-f]{6})"', ptag)
                    phex = fm.group(1).upper() if fm else _def_hex
                    extra_attrs = (
                        f' cricut:layerName="{_cricut_attr_val(_id)}" '
                        f'cricut:layerOutputType="{_cricut_attr_val("Cut")}" '
                        f'cricut:originalOutputType="{_cricut_attr_val("Cut")}" '
                        f'cricut:layerFillColorOriginal="{_cricut_attr_val(phex)}"'
                    )
                    ins = len(ptag) - (2 if ptag.rstrip().endswith("/>") else 1)
                    return ptag[:ins] + extra_attrs + ptag[ins:]
                ep = re.sub(r"<path\b[^>]*>", _annot_extra_path, ep)
            elems.append(ep)

    locked_attr = ' data-palette-locked="1"' if palette_locked else ""
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:cricut="{CRICUT_SVG_NS}" '
        f'width="{w_mm_out:.4f}mm" height="{h_mm_out:.4f}mm" '
        f'viewBox="0 0 {w_pt:.4f} {h_pt:.4f}"{locked_attr}>\n' + "\n".join(elems) + "\n</svg>\n"
    )
    with open(out_svg_path, "w", encoding="utf-8") as f:
        f.write(svg)

    stats["unique_fill_hexes"] = len(used_hexes)
    stats["c_cmd_pct"] = round(100.0 * stats["total_C_cmds"] / max(stats["total_cmds"], 1), 1)
    stats["max_hausdorff_pt"] = round(stats["max_hausdorff_pt"], 3)
    stats["max_hausdorff_mm"] = round(stats["max_hausdorff_pt"] * MM_PER_PT, 3)
    stats["skip_draw_layer_ids"] = skip_draw_ids
    stats["skip_acetate_layer_ids"] = skip_acetate_ids
    stats["skip_gusset_layer_ids"] = skip_gusset_ids
    return stats
