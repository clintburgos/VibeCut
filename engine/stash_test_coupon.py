"""Compiles 20x20 mm Joy Xtra sacrificial test-cut coupons and computes US Letter guillotine trim and nesting guides."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

from contracts import (
    CRICUT_FINISH_MATERIAL_MAP,
    GLITTER_MIN_PEEL_NECK_MM,
    HEX_COLOR_RE,
    JOY_XTRA_HARD_W_MM,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    JOY_XTRA_ROLLER_MARGIN_MM,
    PT_PER_MM,
    SIZE_PRESETS_MM,
    TEST_COUPON_SIZE_MM,
    US_LETTER_H_MM,
    US_LETTER_W_MM,
    VM_PEEL_NECK_FAIL_MM,
    normalize_paper_finish,
)

CRICUT_SVG_NS = "http://developer.cricut.com/schemas/svg/v1"
_BEZIER_CIRCLE_KAPPA = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0
_MM_PER_IN = 25.4
_GUILLOTINE_TRIM_MM = round(US_LETTER_W_MM - JOY_XTRA_HARD_W_MM, 4)  # 6.35 mm (0.25 in)
_NEST_GAP_MM = 3.0
_COUPON_CLEARANCE_MM = 2.0


def _normalize_swatch_hex(swatch_hex: Any, default_hex: str = "#C8232C") -> str:
    """Normalize an input hex color to uppercase '#RRGGBB', falling back to default_hex when blank."""
    if swatch_hex is None or (isinstance(swatch_hex, str) and not swatch_hex.strip()):
        return default_hex
    if not isinstance(swatch_hex, str):
        raise ValueError(f"Expected swatch_hex string, got {type(swatch_hex).__name__}.")
    match = HEX_COLOR_RE.fullmatch(swatch_hex.strip())
    if not match:
        raise ValueError(f"Invalid hex color {swatch_hex!r}; expected '#RRGGBB'.")
    return f"#{match.group(1).upper()}"


def _arch_window_ccw_subpath_pt(
    x_left_mm: float,
    x_right_mm: float,
    y_top_mm: float,
    y_bot_mm: float,
    clamp_left_down: bool = False,
    clamp_right_up: bool = False,
) -> str:
    """Build a CCW (negative signed area in SVG Y-down) arch-top, 90-deg-base aperture subpath in points."""
    w_mm = x_right_mm - x_left_mm
    r_mm = 0.5 * w_mm
    x_mid_mm = 0.5 * (x_left_mm + x_right_mm)
    y_shoulder_mm = y_top_mm + r_mm
    k_mm = _BEZIER_CIRCLE_KAPPA * r_mm

    xl_raw = x_left_mm * PT_PER_MM
    xr_raw = x_right_mm * PT_PER_MM
    xl_pt = (math.ceil(xl_raw * 10000.0) / 10000.0) if clamp_left_down else round(xl_raw, 4)
    xr_pt = (math.floor(xr_raw * 10000.0) / 10000.0) if clamp_right_up else round(xr_raw, 4)
    xm_pt = round(x_mid_mm * PT_PER_MM, 4)
    yt_pt = round(y_top_mm * PT_PER_MM, 4)
    ys_pt = round(y_shoulder_mm * PT_PER_MM, 4)
    yb_pt = round(y_bot_mm * PT_PER_MM, 4)
    k_pt = k_mm * PT_PER_MM

    c1_x1, c1_y1 = xr_pt, round(ys_pt - k_pt, 4)
    c1_x2, c1_y2 = round(xm_pt + k_pt, 4), yt_pt
    c2_x1, c2_y1 = round(xm_pt - k_pt, 4), yt_pt
    c2_x2, c2_y2 = xl_pt, round(ys_pt - k_pt, 4)

    return (
        f"M {xm_pt:.4f} {yb_pt:.4f} "
        f"L {xr_pt:.4f} {yb_pt:.4f} "
        f"L {xr_pt:.4f} {ys_pt:.4f} "
        f"C {c1_x1:.4f} {c1_y1:.4f} {c1_x2:.4f} {c1_y2:.4f} {xm_pt:.4f} {yt_pt:.4f} "
        f"C {c2_x1:.4f} {c2_y1:.4f} {c2_x2:.4f} {c2_y2:.4f} {xl_pt:.4f} {ys_pt:.4f} "
        f"L {xl_pt:.4f} {yb_pt:.4f} Z"
    )


def _outer_chamfered_square_cw_subpath_pt(size_mm: float, chamfer_mm: float) -> str:
    """Build a CW (positive signed area in SVG Y-down) chamfered square spanning [0, size_pt] exactly."""
    max_pt = round(size_mm * PT_PER_MM, 4)
    mid_pt = round(0.5 * size_mm * PT_PER_MM, 4)
    c_pt = round(chamfer_mm * PT_PER_MM, 4)
    hi_pt = round(max_pt - c_pt, 4)

    return (
        f"M {mid_pt:.4f} 0.0000 "
        f"L {hi_pt:.4f} 0.0000 "
        f"L {max_pt:.4f} {c_pt:.4f} "
        f"L {max_pt:.4f} {hi_pt:.4f} "
        f"L {hi_pt:.4f} {max_pt:.4f} "
        f"L {c_pt:.4f} {max_pt:.4f} "
        f"L 0.0000 {hi_pt:.4f} "
        f"L 0.0000 {c_pt:.4f} "
        f"L {c_pt:.4f} 0.0000 Z"
    )


def compile_test_cut_coupon_svg(
    min_neck_mm: float = 1.15,
    paper_finish: str = "matte",
    swatch_hex: str = "#C8232C",
) -> Tuple[str, Dict[str, Any]]:
    """Compile a 1:1 20.00x20.00 mm Joy Xtra sacrificial corner test-cut coupon SVG and telemetry dict."""
    finish = (
        "matte"
        if paper_finish is None or (isinstance(paper_finish, str) and not paper_finish.strip())
        else normalize_paper_finish(paper_finish)
    )
    norm_hex = _normalize_swatch_hex(swatch_hex, default_hex="#C8232C")
    if isinstance(min_neck_mm, bool):
        raise ValueError(f"min_neck_mm must be a finite positive number, got {min_neck_mm!r}.")
    try:
        neck_in = float(min_neck_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"min_neck_mm must be a finite positive number, got {min_neck_mm!r}.") from exc
    if not math.isfinite(neck_in) or neck_in <= 0.0:
        raise ValueError(f"min_neck_mm must be finite and > 0, got {min_neck_mm!r}.")

    floor_neck_mm = GLITTER_MIN_PEEL_NECK_MM if finish == "glitter" else VM_PEEL_NECK_FAIL_MM
    eff_neck_mm = max(floor_neck_mm, min(4.0, neck_in))

    size_mm = float(TEST_COUPON_SIZE_MM)  # 20.00 mm
    outer_chamfer_mm = 1.80
    wall_margin_mm = 4.20
    cx_mm = 0.5 * size_mm

    left_win_x0 = wall_margin_mm
    left_win_x1 = cx_mm - 0.5 * eff_neck_mm
    right_win_x0 = cx_mm + 0.5 * eff_neck_mm
    right_win_x1 = size_mm - wall_margin_mm
    win_y0 = wall_margin_mm
    win_y1 = size_mm - wall_margin_mm

    win_w_mm = left_win_x1 - left_win_x0
    win_h_mm = win_y1 - win_y0
    arch_r_mm = 0.5 * win_w_mm

    hole_left_d = _arch_window_ccw_subpath_pt(
        left_win_x0,
        left_win_x1,
        win_y0,
        win_y1,
        clamp_right_up=True,
    )
    hole_right_d = _arch_window_ccw_subpath_pt(
        right_win_x0,
        right_win_x1,
        win_y0,
        win_y1,
        clamp_left_down=True,
    )
    outer_d = _outer_chamfered_square_cw_subpath_pt(size_mm, outer_chamfer_mm)
    compound_d = f"{hole_left_d} {hole_right_d} {outer_d}"

    box_pt = round(size_mm * PT_PER_MM, 4)
    svg_xml = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:cricut="{CRICUT_SVG_NS}" '
        f'width="{size_mm:.4f}mm" height="{size_mm:.4f}mm" '
        f'viewBox="0 0 {box_pt:.4f} {box_pt:.4f}">\n'
        f'  <g id="L00_TestCoupon">'
        f'<path fill="{norm_hex}" fill-rule="nonzero" d="{compound_d}" '
        f'cricut:layerName="\'L00_TestCoupon\'" '
        f'cricut:layerOutputType="\'Cut\'" '
        f'cricut:originalOutputType="\'Cut\'" '
        f'cricut:layerFillColorOriginal="\'{norm_hex}\'"/>'
        f"</g>\n"
        f"</svg>\n"
    )

    aperture_area_mm2 = win_w_mm * (win_h_mm - arch_r_mm) + 0.5 * math.pi * (arch_r_mm ** 2)
    outer_area_mm2 = (size_mm ** 2) - 2.0 * (outer_chamfer_mm ** 2)
    kept_area_mm2 = outer_area_mm2 - 2.0 * aperture_area_mm2
    finish_label = finish.upper().replace("_", " ")

    metadata: Dict[str, Any] = {
        "layer_id": "L00_TestCoupon",
        "coupon_w_mm": size_mm,
        "coupon_h_mm": size_mm,
        "coupon_size_mm": size_mm,
        "viewbox_pt": box_pt,
        "requested_min_neck_mm": round(neck_in, 4),
        "effective_neck_mm": round(eff_neck_mm, 4),
        "min_neck_floor_mm": round(floor_neck_mm, 4),
        "paper_finish": finish,
        "cricut_material_setting": CRICUT_FINISH_MATERIAL_MAP.get(finish, "Medium Cardstock (80 lb)"),
        "swatch_hex": norm_hex,
        "outer_chamfer_mm": outer_chamfer_mm,
        "outer_wall_margin_mm": wall_margin_mm,
        "window_width_mm": round(win_w_mm, 4),
        "window_height_mm": round(win_h_mm, 4),
        "arch_radius_mm": round(arch_r_mm, 4),
        "swivel_corner_deg": 90.0,
        "swivel_corner_count": 4,
        "bezier_arch_count": 2,
        "aperture_count": 2,
        "aperture_area_mm2": round(aperture_area_mm2, 3),
        "kept_cardstock_area_mm2": round(kept_area_mm2, 3),
        "inner_holes_first": True,
        "expected_pieces": 1,
        "bridge_label": f"{eff_neck_mm:.2f} MM {finish_label} TEST BRIDGE",
    }
    return svg_xml, metadata


def _detect_preset_id(w_mm: float, h_mm: float) -> str:
    """Identify a canonical size preset key matching (w_mm, h_mm) within 0.25 mm tolerance."""
    for key, (pw, ph) in SIZE_PRESETS_MM.items():
        if (abs(w_mm - pw) <= 0.25 and abs(h_mm - ph) <= 0.25) or (
            abs(w_mm - ph) <= 0.25 and abs(h_mm - pw) <= 0.25
        ):
            return key
    return "custom"


def _tally_color_groups(layers: int, swatches: Optional[List[Dict[str, Any]]]) -> List[int]:
    """Group layer counts by normalized (hex, finish) to estimate 2-up shared-color sheet savings."""
    total_layers = max(1, int(layers))
    if not swatches:
        return [1] * total_layers

    counts: Dict[Tuple[str, str], int] = {}
    accounted = 0
    for item in swatches:
        if not isinstance(item, dict):
            continue
        raw_hex = item.get("hex") or item.get("swatch_hex") or item.get("color")
        if not isinstance(raw_hex, str) or not HEX_COLOR_RE.fullmatch(raw_hex.strip()):
            continue
        hx = _normalize_swatch_hex(raw_hex)
        raw_fin = item.get("finish") or item.get("paper_finish") or "matte"
        try:
            fin = normalize_paper_finish(raw_fin) if isinstance(raw_fin, str) and raw_fin.strip() else "matte"
        except ValueError:
            fin = "matte"
        raw_cnt = item.get("count", item.get("layer_count", 1))
        if isinstance(raw_cnt, bool):
            cnt = 1
        else:
            try:
                cnt = max(1, min(1024, int(raw_cnt)))
            except (TypeError, ValueError, OverflowError):
                cnt = 1
        counts[(hx, fin)] = counts.get((hx, fin), 0) + cnt
        accounted += cnt

    if not counts:
        return [1] * total_layers
    groups = list(counts.values())
    if accounted < total_layers:
        groups.extend([1] * (total_layers - accounted))
    return groups


def compute_us_letter_trim_guide(
    w_mm: float,
    h_mm: float,
    layers: int = 8,
    swatches: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compute 8.5x11 in US Letter guillotine trim, offcut coupon placement, and 2-up nesting instructions."""
    if isinstance(w_mm, bool) or isinstance(h_mm, bool):
        raise ValueError(f"Card dimensions must be finite positive numbers, got ({w_mm!r}, {h_mm!r}).")
    try:
        raw_w = float(w_mm)
        raw_h = float(h_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Card dimensions must be finite positive numbers, got ({w_mm!r}, {h_mm!r}).") from exc
    if not (math.isfinite(raw_w) and math.isfinite(raw_h) and raw_w > 0.0 and raw_h > 0.0):
        raise ValueError(f"Card dimensions must be finite positive numbers, got ({w_mm!r}, {h_mm!r}).")

    if isinstance(layers, bool):
        raise ValueError(f"layers must be a positive integer, got {layers!r}.")
    try:
        if isinstance(layers, float) and not math.isfinite(layers):
            raise ValueError(f"layers must be a finite positive integer, got {layers!r}.")
        layer_count = int(layers)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"layers must be a positive integer, got {layers!r}.") from exc
    if layer_count < 1 or layer_count > 1024:
        raise ValueError(f"layers must be between 1 and 1024, got {layers!r}.")
    if swatches is not None and not isinstance(swatches, (list, tuple)):
        raise ValueError("swatches must be a list of dicts or None.")
    if raw_w > JOY_XTRA_MAX_W_MM and raw_h <= JOY_XTRA_MAX_W_MM and raw_w <= JOY_XTRA_MAX_H_MM:
        placed_w, placed_h = raw_h, raw_w
        rotated_for_feed = True
    else:
        placed_w, placed_h = raw_w, raw_h
        rotated_for_feed = False

    preset_id = _detect_preset_id(raw_w, raw_h)
    margin_mm = JOY_XTRA_ROLLER_MARGIN_MM  # 3.175 mm (0.125 in)
    trimmed_w_mm = JOY_XTRA_HARD_W_MM      # 209.55 mm (8.25 in)
    trimmed_h_mm = US_LETTER_H_MM          # 279.40 mm (11.00 in)

    fits_joy_xtra = (placed_w <= JOY_XTRA_MAX_W_MM + 1e-6) and (placed_h <= JOY_XTRA_MAX_H_MM + 1e-6)
    max_trimmed_cut_w = trimmed_w_mm - 2.0 * margin_mm  # 203.20 mm (8.00 in)
    fits_trimmed = fits_joy_xtra and (placed_w <= max_trimmed_cut_w + 1e-6)
    fits_untrimmed = fits_joy_xtra and (placed_w + 2.0 * margin_mm <= US_LETTER_W_MM + 1e-6)

    if not fits_joy_xtra:
        trim_mode = "exceeds_joy_xtra"
        requires_trim = False
        working_w_mm = trimmed_w_mm
    elif fits_trimmed:
        trim_mode = "trim_025in_long_edge"
        requires_trim = True
        working_w_mm = trimmed_w_mm
    else:
        trim_mode = "untrimmed_full_width"
        requires_trim = False
        working_w_mm = US_LETTER_W_MM

    working_h_mm = US_LETTER_H_MM
    trim_mm = _GUILLOTINE_TRIM_MM if requires_trim else 0.0
    trim_in = round(trim_mm / _MM_PER_IN, 4)

    cut_max_x = min(margin_mm + JOY_XTRA_MAX_W_MM, working_w_mm - margin_mm)
    cut_max_y = min(margin_mm + JOY_XTRA_MAX_H_MM, working_h_mm - margin_mm)
    usable_cut_w = max(0.0, cut_max_x - margin_mm)
    usable_cut_h = max(0.0, cut_max_y - margin_mm)

    right_scrap_gross_mm = max(0.0, working_w_mm - placed_w) if fits_joy_xtra else 0.0
    bottom_scrap_gross_mm = max(0.0, working_h_mm - placed_h) if fits_joy_xtra else 0.0
    right_scrap_clear_mm = max(0.0, usable_cut_w - placed_w) if fits_joy_xtra else 0.0
    bottom_scrap_clear_mm = max(0.0, usable_cut_h - placed_h) if fits_joy_xtra else 0.0

    coupon_mm = TEST_COUPON_SIZE_MM
    need_span_mm = coupon_mm + _COUPON_CLEARANCE_MM
    fits_right_scrap = fits_joy_xtra and (right_scrap_clear_mm >= need_span_mm) and (usable_cut_h >= coupon_mm)
    fits_bottom_scrap = fits_joy_xtra and (bottom_scrap_clear_mm >= need_span_mm) and (usable_cut_w >= coupon_mm)
    coupon_fits_in_scrap = bool(fits_right_scrap or fits_bottom_scrap)

    if coupon_fits_in_scrap:
        coupon_x_mm = math.floor((cut_max_x - coupon_mm) * 100.0) / 100.0
        coupon_y_mm = math.floor((cut_max_y - coupon_mm) * 100.0) / 100.0
        if fits_right_scrap and fits_bottom_scrap:
            coupon_zone = "bottom_right_scrap"
        elif fits_bottom_scrap:
            coupon_zone = "bottom_margin_scrap"
        else:
            coupon_zone = "right_margin_scrap"
        coupon_note = (
            f"20x20 mm Sacrificial Test-Cut Coupon fits in {coupon_zone.replace('_', ' ')} "
            f"at ({coupon_x_mm:.2f}, {coupon_y_mm:.2f}) mm — zero extra sheets wasted!"
        )
    else:
        coupon_x_mm = 0.0
        coupon_y_mm = 0.0
        coupon_zone = "separate_scrap_required"
        coupon_note = "Main cut fills usable US Letter envelope; run 20x20 mm test coupon on an offcut bin scrap."

    trimmed_cut_w = trimmed_w_mm - 2.0 * margin_mm  # 203.20 mm on 8.25x11"
    trimmed_cut_h = min(JOY_XTRA_MAX_H_MM, trimmed_h_mm - 2.0 * margin_mm)  # 271.63 mm on 8.25x11"
    nest_vert_2up = (placed_w <= trimmed_cut_w + 1e-6) and (2.0 * placed_h + _NEST_GAP_MM <= trimmed_cut_h + 1e-6)
    nest_horiz_2up = (2.0 * placed_w + _NEST_GAP_MM <= trimmed_cut_w + 1e-6) and (placed_h <= trimmed_cut_h + 1e-6)
    can_nest_2up = bool(fits_joy_xtra and (nest_vert_2up or nest_horiz_2up))
    if nest_vert_2up:
        nest_2up_layout = "vertical_1x2"
        nest_used_w, nest_used_h = placed_w, 2.0 * placed_h + _NEST_GAP_MM
    elif nest_horiz_2up:
        nest_2up_layout = "horizontal_2x1"
        nest_used_w, nest_used_h = 2.0 * placed_w + _NEST_GAP_MM, placed_h
    else:
        nest_2up_layout = "none"
        nest_used_w, nest_used_h = placed_w, placed_h

    coupon_fits_with_2up = bool(
        can_nest_2up
        and coupon_fits_in_scrap
        and (
            (usable_cut_w - nest_used_w >= need_span_mm and usable_cut_h >= coupon_mm)
            or (usable_cut_h - nest_used_h >= need_span_mm and usable_cut_w >= coupon_mm)
        )
    )

    cross_vert_2up = (placed_h <= trimmed_cut_w + 1e-6) and (2.0 * placed_w + _NEST_GAP_MM <= trimmed_cut_h + 1e-6)
    cross_horiz_2up = (2.0 * placed_h + _NEST_GAP_MM <= trimmed_cut_w + 1e-6) and (placed_w <= trimmed_cut_h + 1e-6)
    can_nest_2up_cross_grain = bool(fits_joy_xtra and not can_nest_2up and (cross_vert_2up or cross_horiz_2up))

    cols_1 = int((trimmed_cut_w + _NEST_GAP_MM) // (placed_w + _NEST_GAP_MM)) if placed_w > 0 else 0
    rows_1 = int((trimmed_cut_h + _NEST_GAP_MM) // (placed_h + _NEST_GAP_MM)) if placed_h > 0 else 0
    max_grid_up = max(1, cols_1 * rows_1) if fits_trimmed else (1 if fits_joy_xtra else 0)
    max_up_per_sheet = 2 if can_nest_2up else (1 if fits_joy_xtra else 0)

    color_groups = _tally_color_groups(layer_count, swatches)
    sheets_1up = sum(color_groups)
    if can_nest_2up:
        sheets_nested = sum((cnt + 1) // 2 for cnt in color_groups)
        shared_color_pairs = sum(cnt // 2 for cnt in color_groups)
    else:
        sheets_nested = sheets_1up
        shared_color_pairs = 0
    sheets_saved = max(0, sheets_1up - sheets_nested)

    if not fits_joy_xtra:
        trim_instruction = (
            f"Card ({placed_w:.1f}x{placed_h:.1f} mm) exceeds Joy Xtra cut envelope "
            f"({JOY_XTRA_MAX_W_MM:.2f}x{JOY_XTRA_MAX_H_MM:.2f} mm)."
        )
    elif requires_trim:
        trim_instruction = (
            "Guillotine 0.25 in (6.35 mm) off the 11.00 in right long edge "
            "(215.90 -> 209.55 mm / 8.25 x 11.00 in) so the sheet clears the Joy Xtra star-wheel guide rail without buckling."
        )
    else:
        trim_instruction = (
            "Feed untrimmed 8.50 x 11.00 in (215.90 x 279.40 mm) US Letter aligned flush to the left mat guide rail; "
            "width exceeds the 8.25 in trimmed sheet budget."
        )

    if can_nest_2up:
        nesting_instruction = (
            f"2-up nesting ready on one 8.25 x 11.00 in sheet ({nest_2up_layout.replace('_', ' ')}) "
            f"whenever two layers share a cardstock color."
        )
    else:
        nesting_instruction = "1-up grain-aligned cut per 8.25 x 11.00 in US Letter sheet."

    return {
        "preset_id": preset_id,
        "card_w_mm": round(raw_w, 2),
        "card_h_mm": round(raw_h, 2),
        "placed_w_mm": round(placed_w, 2),
        "placed_h_mm": round(placed_h, 2),
        "placed_w_in": round(placed_w / _MM_PER_IN, 3),
        "placed_h_in": round(placed_h / _MM_PER_IN, 3),
        "rotated_for_feed": rotated_for_feed,
        "us_letter_w_mm": US_LETTER_W_MM,
        "us_letter_h_mm": US_LETTER_H_MM,
        "us_letter_w_in": round(US_LETTER_W_MM / _MM_PER_IN, 2),
        "us_letter_h_in": round(US_LETTER_H_MM / _MM_PER_IN, 2),
        "trimmed_sheet_w_mm": trimmed_w_mm,
        "trimmed_sheet_h_mm": trimmed_h_mm,
        "trimmed_sheet_w_in": round(trimmed_w_mm / _MM_PER_IN, 2),
        "trimmed_sheet_h_in": round(trimmed_h_mm / _MM_PER_IN, 2),
        "guillotine_trim_mm": round(trim_mm, 2),
        "guillotine_trim_in": trim_in,
        "trim_edge": "right_long_edge" if requires_trim else "none",
        "trim_mode": trim_mode,
        "fits_joy_xtra": fits_joy_xtra,
        "fits_untrimmed_us_letter": fits_untrimmed,
        "fits_trimmed_us_letter": fits_trimmed,
        "requires_guillotine_trim": requires_trim,
        "anti_buckle_rail_clearance": requires_trim,
        "working_sheet_w_mm": round(working_w_mm, 2),
        "working_sheet_h_mm": round(working_h_mm, 2),
        "working_sheet_w_in": round(working_w_mm / _MM_PER_IN, 2),
        "working_sheet_h_in": round(working_h_mm / _MM_PER_IN, 2),
        "roller_margin_mm": margin_mm,
        "guillotine_offcut_strip": {
            "width_mm": round(trim_mm, 2),
            "height_mm": US_LETTER_H_MM,
            "width_in": round(trim_mm / _MM_PER_IN, 3),
            "height_in": round(US_LETTER_H_MM / _MM_PER_IN, 2),
        },
        "right_scrap_strip": {
            "width_mm": round(right_scrap_gross_mm, 2),
            "clear_width_mm": round(right_scrap_clear_mm, 2),
            "height_mm": round(working_h_mm, 2),
            "width_in": round(right_scrap_gross_mm / _MM_PER_IN, 3),
            "clear_width_in": round(right_scrap_clear_mm / _MM_PER_IN, 3),
            "height_in": round(working_h_mm / _MM_PER_IN, 2),
        },
        "bottom_scrap_strip": {
            "width_mm": round(working_w_mm, 2),
            "height_mm": round(bottom_scrap_gross_mm, 2),
            "clear_height_mm": round(bottom_scrap_clear_mm, 2),
            "width_in": round(working_w_mm / _MM_PER_IN, 2),
            "height_in": round(bottom_scrap_gross_mm / _MM_PER_IN, 3),
            "clear_height_in": round(bottom_scrap_clear_mm / _MM_PER_IN, 3),
        },
        "test_coupon_size_mm": coupon_mm,
        "test_coupon_size_in": round(coupon_mm / _MM_PER_IN, 3),
        "coupon_fits_in_scrap": coupon_fits_in_scrap,
        "extra_sheets_wasted": 0 if coupon_fits_in_scrap else 1,
        "zero_extra_sheets_wasted": coupon_fits_in_scrap,
        "coupon_placement": {
            "fits": coupon_fits_in_scrap,
            "fits_with_2up": coupon_fits_with_2up,
            "zone": coupon_zone,
            "x_mm": coupon_x_mm,
            "y_mm": coupon_y_mm,
            "w_mm": coupon_mm,
            "h_mm": coupon_mm,
            "note": coupon_note,
        },
        "can_nest_2up": can_nest_2up,
        "nest_2up_layout": nest_2up_layout,
        "can_nest_2up_cross_grain": can_nest_2up_cross_grain,
        "max_up_per_sheet": max_up_per_sheet,
        "max_grid_up_per_sheet": max_grid_up,
        "layers": layer_count,
        "sheets_required_1up": sheets_1up,
        "sheets_required_nested": sheets_nested,
        "shared_color_pairs": shared_color_pairs,
        "sheets_saved_by_2up": sheets_saved,
        "trim_instruction": trim_instruction,
        "nesting_instruction": nesting_instruction,
    }
