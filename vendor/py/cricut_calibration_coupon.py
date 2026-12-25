"""Deterministic 4x4 in (101.6x101.6 mm) Cricut Joy Xtra Stage-1 calibration and torture coupon SVG generator."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple, Union

from contracts import (
    JOY_XTRA_FINE_PEN_WIDTH_PT,
    MM_PER_PT,
    PT_PER_MM,
    snap_to_joy_xtra_pen_hex,
)

CRICUT_SVG_NS = "http://developer.cricut.com/schemas/svg/v1"
COUPON_W_MM = 101.6
COUPON_H_MM = 101.6
COUPON_VIEWBOX_W_PT = COUPON_W_MM * PT_PER_MM  # 288.0000 pt exact
COUPON_VIEWBOX_H_PT = COUPON_H_MM * PT_PER_MM  # 288.0000 pt exact
CALIPER_FRAME_MM = 100.0
NOTCH_PITCH_MM = 50.0
DEFAULT_COUPON_HEX = "#F6F1E3"
DEFAULT_PEN_HEX = "#000101"

# Exact cubic Bezier kappa for a 90-degree circular arc: 4 * (sqrt(2) - 1) / 3
_KAPPA = 4.0 * (math.sqrt(2.0) - 1.0) / 3.0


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


def _fmt_pt(mm_val: float) -> str:
    """Convert millimeters to pt formatted to 3 decimals (0.00035 mm resolution)."""
    pt_val = float(mm_val) * PT_PER_MM
    if abs(pt_val) < 1e-9:
        pt_val = 0.0
    s = f"{pt_val:.3f}".rstrip("0").rstrip(".")
    return "0" if s in ("", "-0") else s


def _ring_signed_area_mm2(pts: Sequence[Tuple[float, float]]) -> float:
    """Return mathematical signed shoelace area of a closed polygon ring in mm^2."""
    n = len(pts)
    if n < 3:
        return 0.0
    acc = 0.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        acc += x0 * y1 - x1 * y0
    return 0.5 * acc


def _polygon_ring_d_pt(
    pts_mm: Sequence[Tuple[float, float]],
    *,
    want_positive_area: bool,
) -> Tuple[str, float]:
    """Emit a closed polygon ring with enforced winding and an exact 180-deg mid-edge M..Z seam."""
    pts = list(pts_mm)
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    if len(pts) < 3:
        raise ValueError("Polygon ring requires at least 3 distinct vertices.")

    area = _ring_signed_area_mm2(pts)
    if abs(area) < 1e-6:
        raise ValueError("Degenerate zero-area polygon ring.")
    if (want_positive_area and area < 0.0) or ((not want_positive_area) and area > 0.0):
        pts.reverse()
        area = -area

    # Place M..Z plunge/closure seam at the exact midpoint of the longest straight edge (180-deg tangent).
    n = len(pts)
    best_i = 0
    best_len = -1.0
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        elen = math.hypot(x1 - x0, y1 - y0)
        if elen > best_len:
            best_len = elen
            best_i = i

    ax, ay = pts[best_i]
    bx, by = pts[(best_i + 1) % n]
    mx, my = 0.5 * (ax + bx), 0.5 * (ay + by)

    cmds = [f"M {_fmt_pt(mx)} {_fmt_pt(my)}"]
    for step in range(1, n + 1):
        vx, vy = pts[(best_i + step) % n]
        cmds.append(f"L {_fmt_pt(vx)} {_fmt_pt(vy)}")
    cmds.append("Z")
    return " ".join(cmds), area


def _rect_hole_d_pt(x0: float, y0: float, w: float, h: float) -> Tuple[str, float]:
    """Emit a negative-winding rectangular cutout hole with mid-edge seam."""
    pts = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h), (x0, y0 + h)]
    return _polygon_ring_d_pt(pts, want_positive_area=False)


def _circle_ring_d_pt(
    cx: float,
    cy: float,
    r: float,
    *,
    want_positive_area: bool = False,
) -> Tuple[str, float]:
    """Emit a 4-cubic-arc exact circle with enforced winding and 180-deg C1-smooth seam."""
    k = float(r) * _KAPPA
    if want_positive_area:
        # (cx+r, cy) -> (cx, cy+r) -> (cx-r, cy) -> (cx, cy-r) -> close: positive shoelace area
        d = (
            f"M {_fmt_pt(cx + r)} {_fmt_pt(cy)} "
            f"C {_fmt_pt(cx + r)} {_fmt_pt(cy + k)} {_fmt_pt(cx + k)} {_fmt_pt(cy + r)} {_fmt_pt(cx)} {_fmt_pt(cy + r)} "
            f"C {_fmt_pt(cx - k)} {_fmt_pt(cy + r)} {_fmt_pt(cx - r)} {_fmt_pt(cy + k)} {_fmt_pt(cx - r)} {_fmt_pt(cy)} "
            f"C {_fmt_pt(cx - r)} {_fmt_pt(cy - k)} {_fmt_pt(cx - k)} {_fmt_pt(cy - r)} {_fmt_pt(cx)} {_fmt_pt(cy - r)} "
            f"C {_fmt_pt(cx + k)} {_fmt_pt(cy - r)} {_fmt_pt(cx + r)} {_fmt_pt(cy - k)} {_fmt_pt(cx + r)} {_fmt_pt(cy)} Z"
        )
        return d, math.pi * r * r

    # Negative shoelace area (interior cutout hole opposite to outer perimeter)
    d = (
        f"M {_fmt_pt(cx + r)} {_fmt_pt(cy)} "
        f"C {_fmt_pt(cx + r)} {_fmt_pt(cy - k)} {_fmt_pt(cx + k)} {_fmt_pt(cy - r)} {_fmt_pt(cx)} {_fmt_pt(cy - r)} "
        f"C {_fmt_pt(cx - k)} {_fmt_pt(cy - r)} {_fmt_pt(cx - r)} {_fmt_pt(cy - k)} {_fmt_pt(cx - r)} {_fmt_pt(cy)} "
        f"C {_fmt_pt(cx - r)} {_fmt_pt(cy + k)} {_fmt_pt(cx - k)} {_fmt_pt(cy + r)} {_fmt_pt(cx)} {_fmt_pt(cy + r)} "
        f"C {_fmt_pt(cx + k)} {_fmt_pt(cy + r)} {_fmt_pt(cx + r)} {_fmt_pt(cy + k)} {_fmt_pt(cx + r)} {_fmt_pt(cy)} Z"
    )
    return d, -math.pi * r * r


def _arched_window_hole_d_pt(x_left: float, y_bottom: float, width_mm: float, wall_h_mm: float) -> Tuple[str, float]:
    """Emit a negative-winding arched window cutout with C1 cubic arch and bottom mid-edge seam."""
    r = 0.5 * float(width_mm)
    k = r * _KAPPA
    cx = float(x_left) + r
    x_right = float(x_left) + float(width_mm)
    y_spring = float(y_bottom) - float(wall_h_mm)
    y_top = y_spring - r
    # Traverse bottom-mid -> bottom-right -> spring-right -> arch-top -> spring-left -> bottom-left -> Z (negative area)
    d = (
        f"M {_fmt_pt(cx)} {_fmt_pt(y_bottom)} "
        f"L {_fmt_pt(x_right)} {_fmt_pt(y_bottom)} "
        f"L {_fmt_pt(x_right)} {_fmt_pt(y_spring)} "
        f"C {_fmt_pt(x_right)} {_fmt_pt(y_spring - k)} {_fmt_pt(cx + k)} {_fmt_pt(y_top)} {_fmt_pt(cx)} {_fmt_pt(y_top)} "
        f"C {_fmt_pt(cx - k)} {_fmt_pt(y_top)} {_fmt_pt(x_left)} {_fmt_pt(y_spring - k)} {_fmt_pt(x_left)} {_fmt_pt(y_spring)} "
        f"L {_fmt_pt(x_left)} {_fmt_pt(y_bottom)} Z"
    )
    area = -(float(width_mm) * float(wall_h_mm) + 0.5 * math.pi * r * r)
    return d, area


def _eyelet_moat_hole_d_pt(cx: float, cy: float, r_in: float = 3.4, r_out: float = 6.4) -> Tuple[str, float]:
    """Emit a C1-smooth U-shaped semicircular moat carving a 1.8 mm solid lug rim around the 3.2 mm eyelet bore."""
    r_mid = 0.5 * (r_in + r_out)
    r_cap = 0.5 * (r_out - r_in)
    ko = r_out * _KAPPA
    ki = r_in * _KAPPA
    kc = r_cap * _KAPPA
    # Outer upper semicircle right->top->left, left semicircular endcap, inner upper semicircle left->top->right, right endcap
    d = (
        f"M {_fmt_pt(cx + r_out)} {_fmt_pt(cy)} "
        f"C {_fmt_pt(cx + r_out)} {_fmt_pt(cy - ko)} {_fmt_pt(cx + ko)} {_fmt_pt(cy - r_out)} {_fmt_pt(cx)} {_fmt_pt(cy - r_out)} "
        f"C {_fmt_pt(cx - ko)} {_fmt_pt(cy - r_out)} {_fmt_pt(cx - r_out)} {_fmt_pt(cy - ko)} {_fmt_pt(cx - r_out)} {_fmt_pt(cy)} "
        f"C {_fmt_pt(cx - r_out)} {_fmt_pt(cy + kc)} {_fmt_pt(cx - r_mid - kc)} {_fmt_pt(cy + r_cap)} {_fmt_pt(cx - r_mid)} {_fmt_pt(cy + r_cap)} "
        f"C {_fmt_pt(cx - r_mid + kc)} {_fmt_pt(cy + r_cap)} {_fmt_pt(cx - r_in)} {_fmt_pt(cy + kc)} {_fmt_pt(cx - r_in)} {_fmt_pt(cy)} "
        f"C {_fmt_pt(cx - r_in)} {_fmt_pt(cy - ki)} {_fmt_pt(cx - ki)} {_fmt_pt(cy - r_in)} {_fmt_pt(cx)} {_fmt_pt(cy - r_in)} "
        f"C {_fmt_pt(cx + ki)} {_fmt_pt(cy - r_in)} {_fmt_pt(cx + r_in)} {_fmt_pt(cy - ki)} {_fmt_pt(cx + r_in)} {_fmt_pt(cy)} "
        f"C {_fmt_pt(cx + r_in)} {_fmt_pt(cy + kc)} {_fmt_pt(cx + r_mid - kc)} {_fmt_pt(cy + r_cap)} {_fmt_pt(cx + r_mid)} {_fmt_pt(cy + r_cap)} "
        f"C {_fmt_pt(cx + r_mid + kc)} {_fmt_pt(cy + r_cap)} {_fmt_pt(cx + r_out)} {_fmt_pt(cy + kc)} {_fmt_pt(cx + r_out)} {_fmt_pt(cy)} Z"
    )
    area = -(0.5 * math.pi * (r_out * r_out - r_in * r_in) + math.pi * r_cap * r_cap)
    return d, area


def _cubic_s_ribbon_hole_d_pt(
    x0: float,
    y_mid: float,
    length_mm: float = 60.0,
    amp_mm: float = 2.2,
    width_mm: float = 2.6,
) -> Tuple[str, float]:
    """Emit a pure-cubic C1-smooth S-curve wave ribbon cutout with semicircular endcaps (negative area)."""
    half_w = 0.5 * float(width_mm)
    k = half_w * _KAPPA
    half_l = 0.5 * float(length_mm)
    xm = x0 + half_l
    x1 = x0 + float(length_mm)
    # Horizontal tangents at x0 (crest y_mid - amp), xm (trough y_mid + amp), x1 (crest y_mid - amp)
    yc = y_mid - amp_mm
    yt = y_mid + amp_mm
    dx = half_l / 3.0

    # Top rail right->left (y - half_w), left semicircular endcap, bottom rail left->right (y + half_w), right endcap
    d = (
        f"M {_fmt_pt(x1)} {_fmt_pt(yc - half_w)} "
        f"C {_fmt_pt(x1 - dx)} {_fmt_pt(yc - half_w)} {_fmt_pt(xm + dx)} {_fmt_pt(yt - half_w)} {_fmt_pt(xm)} {_fmt_pt(yt - half_w)} "
        f"C {_fmt_pt(xm - dx)} {_fmt_pt(yt - half_w)} {_fmt_pt(x0 + dx)} {_fmt_pt(yc - half_w)} {_fmt_pt(x0)} {_fmt_pt(yc - half_w)} "
        f"C {_fmt_pt(x0 - k)} {_fmt_pt(yc - half_w)} {_fmt_pt(x0 - half_w)} {_fmt_pt(yc - k)} {_fmt_pt(x0 - half_w)} {_fmt_pt(yc)} "
        f"C {_fmt_pt(x0 - half_w)} {_fmt_pt(yc + k)} {_fmt_pt(x0 - k)} {_fmt_pt(yc + half_w)} {_fmt_pt(x0)} {_fmt_pt(yc + half_w)} "
        f"C {_fmt_pt(x0 + dx)} {_fmt_pt(yc + half_w)} {_fmt_pt(xm - dx)} {_fmt_pt(yt + half_w)} {_fmt_pt(xm)} {_fmt_pt(yt + half_w)} "
        f"C {_fmt_pt(xm + dx)} {_fmt_pt(yt + half_w)} {_fmt_pt(x1 - dx)} {_fmt_pt(yc + half_w)} {_fmt_pt(x1)} {_fmt_pt(yc + half_w)} "
        f"C {_fmt_pt(x1 + k)} {_fmt_pt(yc + half_w)} {_fmt_pt(x1 + half_w)} {_fmt_pt(yc + k)} {_fmt_pt(x1 + half_w)} {_fmt_pt(yc)} "
        f"C {_fmt_pt(x1 + half_w)} {_fmt_pt(yc - k)} {_fmt_pt(x1 + k)} {_fmt_pt(yc - half_w)} {_fmt_pt(x1)} {_fmt_pt(yc - half_w)} Z"
    )
    approx_area = -(float(length_mm) * float(width_mm) + math.pi * half_w * half_w)
    return d, approx_area


def _outer_calibration_frame_pts_mm() -> List[Tuple[float, float]]:
    """Build the dual-datum outer frame: 100.00x100.00 mm main flats, 101.60x101.60 mm datum tabs, 50.00 mm V-notches."""
    lo = 0.80
    hi = 100.80  # hi - lo = 100.0000 mm exact caliper flat-to-flat
    # 50.00 mm V-notches centered at 25.80 and 75.80 (mouth +-2.00 mm, inward depth 2.00 mm -> 90-deg tip, 135-deg shoulders)
    n1, n2 = 25.80, 75.80
    nw, nd = 2.00, 2.00
    # Centered 30.00 mm 4.000-inch datum flat [35.80, 65.80] stepping outward 0.80 mm via 45-deg chamfers (1.131 mm)
    t1, t2 = 35.80, 65.80
    c_off = 0.80

    pts: List[Tuple[float, float]] = [
        # Top edge: left -> right
        (lo, lo),
        (n1 - nw, lo),
        (n1, lo + nd),
        (n1 + nw, lo),
        (t1 - c_off, lo),
        (t1, 0.0),
        (t2, 0.0),
        (t2 + c_off, lo),
        (n2 - nw, lo),
        (n2, lo + nd),
        (n2 + nw, lo),
        (hi, lo),
        # Right edge: top -> bottom
        (hi, n1 - nw),
        (hi - nd, n1),
        (hi, n1 + nw),
        (hi, t1 - c_off),
        (COUPON_W_MM, t1),
        (COUPON_W_MM, t2),
        (hi, t2 + c_off),
        (hi, n2 - nw),
        (hi - nd, n2),
        (hi, n2 + nw),
        (hi, hi),
        # Bottom edge: right -> left
        (n2 + nw, hi),
        (n2, hi - nd),
        (n2 - nw, hi),
        (t2 + c_off, hi),
        (t2, COUPON_H_MM),
        (t1, COUPON_H_MM),
        (t1 - c_off, hi),
        (n1 + nw, hi),
        (n1, hi - nd),
        (n1 - nw, hi),
        (lo, hi),
        # Left edge: bottom -> top
        (lo, n2 + nw),
        (lo + nd, n2),
        (lo, n2 - nw),
        (lo, t2 + c_off),
        (0.0, t2),
        (0.0, t1),
        (lo, t1 - c_off),
        (lo, n1 + nw),
        (lo + nd, n1),
        (lo, n1 - nw),
    ]
    return pts


def _zone2_peel_ladder_holes() -> Tuple[List[Tuple[str, float]], Dict[str, Any]]:
    """Zone 2: 0.8, 1.0 mm cantilever peel strips + 1.2, 1.5, 2.0 mm double-anchored bridges."""
    y0, y1 = 10.5, 22.5  # 12.0 mm tall windows
    tip_y = 19.5  # 9.0 mm long cantilever strips, 3.0 mm bottom clearance gap

    # Comb window enclosing 0.80 mm [17.0..17.8] and 1.00 mm [25.0..26.0] cantilever peel strips
    comb_pts = [
        (10.0, y0),
        (17.0, y0),
        (17.0, tip_y),
        (17.8, tip_y),
        (17.8, y0),
        (25.0, y0),
        (25.0, tip_y),
        (26.0, tip_y),
        (26.0, y0),
        (34.8, y0),
        (34.8, y1),
        (10.0, y1),
    ]
    holes: List[Tuple[str, float]] = [
        _polygon_ring_d_pt(comb_pts, want_positive_area=False),
        # 1.20 mm bridge: x in [34.8, 36.0]
        _rect_hole_d_pt(36.0, y0, 15.0, y1 - y0),
        # 1.50 mm bridge: x in [51.0, 52.5]
        _rect_hole_d_pt(52.5, y0, 15.0, y1 - y0),
        # 2.00 mm bridge: x in [67.5, 69.5]
        _rect_hole_d_pt(69.5, y0, 20.0, y1 - y0),
    ]
    meta = {
        "name": "Zone 2: Peel-Neck Strip & Bridge Ladder",
        "bbox_mm": [10.0, y0, 89.5, y1],
        "strips_mm": [0.8, 1.0, 1.2, 1.5, 2.0],
        "strip_x_centers_mm": [17.4, 25.5, 35.4, 51.75, 68.5],
        "cantilever_mm": [0.8, 1.0],
        "bridges_mm": [1.2, 1.5, 2.0],
    }
    return holes, meta


def _isosceles_dart_pts(
    apex_x: float,
    apex_y: float,
    angle_deg: float,
    leg_mm: float,
    direction: str,
) -> List[Tuple[float, float]]:
    """Build an isosceles wedge/dart polygon with exact apex angle pointing right (+X) or up (-Y)."""
    half_rad = math.radians(0.5 * float(angle_deg))
    h = float(leg_mm) * math.cos(half_rad)
    half_b = float(leg_mm) * math.sin(half_rad)
    if direction == "right":
        return [
            (apex_x, apex_y),
            (apex_x - h, apex_y - half_b),
            (apex_x - h, apex_y + half_b),
        ]
    if direction == "up":
        return [
            (apex_x, apex_y),
            (apex_x + half_b, apex_y + h),
            (apex_x - half_b, apex_y + h),
        ]
    raise ValueError(f"Unsupported dart direction: {direction!r}")


def _zone3_acute_tear_stars() -> Tuple[List[Tuple[str, float]], Dict[str, Any]]:
    """Zone 3: 30, 45, 60, 90 deg swivel-blade tear darts alternating X and Y travel axes."""
    specs = [
        (30.0, 21.0, 33.5, 9.0, "right"),
        (45.0, 34.0, 28.5, 9.0, "up"),
        (60.0, 57.0, 33.5, 9.0, "right"),
        (90.0, 76.0, 29.0, 8.0, "up"),
    ]
    holes: List[Tuple[str, float]] = []
    items = []
    for deg, ax, ay, leg, direction in specs:
        pts = _isosceles_dart_pts(ax, ay, deg, leg, direction)
        holes.append(_polygon_ring_d_pt(pts, want_positive_area=False))
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        items.append({
            "angle_deg": deg,
            "axis": direction,
            "apex_mm": [ax, ay],
            "bbox_mm": [round(min(xs), 3), round(min(ys), 3), round(max(xs), 3), round(max(ys), 3)],
        })
    meta = {
        "name": "Zone 3: Acute Corner Swivel-Blade Tear Array",
        "bbox_mm": [12.0, 28.5, 82.0, 38.0],
        "angles_deg": [30, 45, 60, 90],
        "darts": items,
    }
    return holes, meta


def _zone4_window_grid() -> Tuple[List[Tuple[str, float]], Dict[str, Any]]:
    """Zone 4: 2.0, 3.0, 4.0 mm arched and rectangular architectural window cutouts."""
    y_base = 50.0
    holes: List[Tuple[str, float]] = [
        # Arched windows: width w, wall height = w, arch radius = w/2
        _arched_window_hole_d_pt(11.0, y_base, 2.0, 2.0),
        _arched_window_hole_d_pt(17.0, y_base, 3.0, 3.0),
        _arched_window_hole_d_pt(24.0, y_base, 4.0, 4.0),
        # Rectangular windows: w x 1.5*w
        _rect_hole_d_pt(34.0, y_base - 3.0, 2.0, 3.0),
        _rect_hole_d_pt(40.0, y_base - 4.5, 3.0, 4.5),
        _rect_hole_d_pt(47.0, y_base - 6.0, 4.0, 6.0),
    ]
    meta = {
        "name": "Zone 4: Architectural Window Cutout Grid",
        "bbox_mm": [11.0, 44.0, 51.0, y_base],
        "widths_mm": [2.0, 3.0, 4.0],
        "arched_x_mm": [11.0, 17.0, 24.0],
        "rect_x_mm": [34.0, 40.0, 47.0],
    }
    return holes, meta


def _zone5_eyelet_and_pinholes() -> Tuple[List[Tuple[str, float]], Dict[str, Any]]:
    """Zone 5: 3.2 mm ornament eyelet bore (1.8 mm solid rim) + diagonal 1.8 mm registration pinhole pair."""
    eyelet_cx, eyelet_cy = 78.0, 52.0
    bore_r = 1.60       # 3.20 mm bore diameter
    rim_mm = 1.80       # 1.80 mm solid cardstock rim
    moat_in = bore_r + rim_mm   # 3.40 mm
    moat_out = moat_in + 3.00   # 6.40 mm (3.00 mm wide moat channel)
    pin_r = 0.90        # 1.80 mm registration pinhole diameter (2.545 mm^2)
    pin_coords = [(4.80, 4.80), (96.80, 96.80)]

    holes: List[Tuple[str, float]] = [
        _circle_ring_d_pt(pin_coords[0][0], pin_coords[0][1], pin_r, want_positive_area=False),
        _circle_ring_d_pt(pin_coords[1][0], pin_coords[1][1], pin_r, want_positive_area=False),
        _circle_ring_d_pt(eyelet_cx, eyelet_cy, bore_r, want_positive_area=False),
        _eyelet_moat_hole_d_pt(eyelet_cx, eyelet_cy, r_in=moat_in, r_out=moat_out),
    ]
    meta = {
        "name": "Zone 5: Ornament Eyelet & Registration Pinhole Gauge",
        "eyelet_center_mm": [eyelet_cx, eyelet_cy],
        "eyelet_bore_mm": 3.20,
        "eyelet_rim_mm": rim_mm,
        "eyelet_bbox_mm": [eyelet_cx - moat_out, eyelet_cy - moat_out, eyelet_cx + moat_out, eyelet_cy + 1.5],
        "pinhole_diameter_mm": 1.80,
        "pinholes_mm": [[p[0], p[1]] for p in pin_coords],
    }
    return holes, meta


def _translate_pts(pts: Sequence[Tuple[float, float]], ox: float, oy: float) -> List[Tuple[float, float]]:
    return [(ox + x, oy + y) for x, y in pts]


def _stencil_glyph_polys_mm(char: str, ox: float, oy: float) -> List[List[Tuple[float, float]]]:
    """Return 100%-connected-sheet stencil cutout polygons for bold 7.6 mm 'JOY' / '2026' glyphs."""
    h = 7.6
    if char == "J":
        # Width 4.4, stroke 1.6, all 90-deg corners, single simple polygon
        pts = [
            (2.8, 0.0), (4.4, 0.0), (4.4, h), (0.0, h),
            (0.0, 4.8), (1.6, 4.8), (1.6, 6.0), (2.8, 6.0),
        ]
        return [_translate_pts(pts, ox, oy)]
    if char == "O":
        # Width 6.6, stroke 1.5, split cleanly by 1.4 mm top/bottom stencil bridges (no floating counter island!)
        left_c = [
            (0.0, 0.0), (2.6, 0.0), (2.6, 1.5), (1.5, 1.5),
            (1.5, h - 1.5), (2.6, h - 1.5), (2.6, h), (0.0, h),
        ]
        right_c = [
            (4.0, 0.0), (6.6, 0.0), (6.6, h), (4.0, h),
            (4.0, h - 1.5), (5.1, h - 1.5), (5.1, 1.5), (4.0, 1.5),
        ]
        return [_translate_pts(left_c, ox, oy), _translate_pts(right_c, ox, oy)]
    if char == "Y":
        # Width 5.6, stem 1.6, crotch angle 53.1 deg, top arm angles 63.4 deg (all >> 34 deg)
        pts = [
            (0.0, 0.0), (1.7, 0.0), (2.8, 2.2), (3.9, 0.0),
            (5.6, 0.0), (3.6, 4.0), (3.6, h), (2.0, h), (2.0, 4.0),
        ]
        return [_translate_pts(pts, ox, oy)]
    if char == "2":
        # Width 4.8, stroke 1.4, cavity webs 1.70 mm (> 1.05 mm), all 90-deg corners
        pts = [
            (0.0, 0.0), (4.8, 0.0), (4.8, 4.5), (1.4, 4.5),
            (1.4, 6.2), (4.8, 6.2), (4.8, h), (0.0, h),
            (0.0, 3.1), (3.4, 3.1), (3.4, 1.4), (0.0, 1.4),
        ]
        return [_translate_pts(pts, ox, oy)]
    if char == "0":
        # Width 5.8, stroke 1.4, split by 1.30 mm top/bottom stencil bridges (no floating counter island!)
        left_c = [
            (0.0, 0.0), (2.25, 0.0), (2.25, 1.4), (1.4, 1.4),
            (1.4, h - 1.4), (2.25, h - 1.4), (2.25, h), (0.0, h),
        ]
        right_c = [
            (3.55, 0.0), (5.8, 0.0), (5.8, h), (3.55, h),
            (3.55, h - 1.4), (4.4, h - 1.4), (4.4, 1.4), (3.55, 1.4),
        ]
        return [_translate_pts(left_c, ox, oy), _translate_pts(right_c, ox, oy)]
    if char == "6":
        # Width 4.8, stroke 1.4, full crossbar + 1.30 mm bottom-left bridge (x=1.4..2.7) keeps counter attached!
        pts = [
            (0.0, 0.0), (4.8, 0.0), (4.8, 1.4), (1.4, 1.4),
            (1.4, 3.1), (4.8, 3.1), (4.8, h), (2.7, h),
            (2.7, 6.2), (3.4, 6.2), (3.4, 4.5), (1.4, 4.5),
            (1.4, h), (0.0, h),
        ]
        return [_translate_pts(pts, ox, oy)]
    raise ValueError(f"Unsupported stencil glyph: {char!r}")


def _zone6_typography_and_scurve() -> Tuple[List[Tuple[str, float]], Dict[str, Any]]:
    """Zone 6: Bold cut-only stencil 'JOY' / '2026' letters + smooth cubic Bezier S-curve ribbon."""
    y_text = 56.0
    glyph_layout = [
        ("J", 10.0),
        ("O", 16.4),
        ("Y", 25.0),
        ("2", 35.0),
        ("0", 41.8),
        ("2", 49.6),
        ("6", 56.4),
    ]
    holes: List[Tuple[str, float]] = []
    for ch, gx in glyph_layout:
        for poly in _stencil_glyph_polys_mm(ch, gx, y_text):
            holes.append(_polygon_ring_d_pt(poly, want_positive_area=False))

    # Smooth pure-cubic S-curve ribbon spanning x in [18..78], y centered at 72.4 (5.2 mm peak-to-trough sweep)
    s_d, s_area = _cubic_s_ribbon_hole_d_pt(x0=18.0, y_mid=72.4, length_mm=60.0, amp_mm=2.6, width_mm=2.6)
    holes.append((s_d, s_area))

    meta = {
        "name": "Zone 6: Cut-Only Stencil Typography & Cubic S-Curve Ribbon",
        "text": "JOY 2026",
        "text_bbox_mm": [10.0, y_text, 61.2, y_text + 7.6],
        "scurve_bbox_mm": [16.7, 68.5, 79.3, 76.3],
        "scurve_width_mm": 2.6,
    }
    return holes, meta


def _zone7_registration_targets_and_pen() -> Tuple[List[Tuple[str, float]], str, Dict[str, Any]]:
    """Zone 7: Three 6.0 mm circular reference bores + optional 0.40 mm Joy Fine-Point Pen registration crosshairs."""
    centers = [(20.0, 87.5), (44.0, 87.5), (68.0, 87.5)]
    bore_r = 3.00  # 6.00 mm circular cutouts (area = 28.27 mm^2)
    holes = [_circle_ring_d_pt(cx, cy, bore_r, want_positive_area=False) for cx, cy in centers]

    # Pen strokes stay >= 0.90 mm strictly inside solid host cardstock (zero hole crossings, zero edge-drift warnings!)
    pen_parts: List[str] = []
    ring_r = 4.20   # 8.40 mm concentric ring -> exact 1.20 mm radial clearance around 6.00 mm cut bore
    tick_in = 3.90  # 0.90 mm clear of cut bore rim
    tick_out = 6.00
    for cx, cy in centers:
        ring_d, _ = _circle_ring_d_pt(cx, cy, ring_r, want_positive_area=True)
        pen_parts.append(ring_d)
        # 4 cardinal radial crosshair rays (N, S, E, W) strictly on solid paper outside the cut bore
        pen_parts.append(f"M {_fmt_pt(cx - tick_out)} {_fmt_pt(cy)} L {_fmt_pt(cx - tick_in)} {_fmt_pt(cy)}")
        pen_parts.append(f"M {_fmt_pt(cx + tick_in)} {_fmt_pt(cy)} L {_fmt_pt(cx + tick_out)} {_fmt_pt(cy)}")
        pen_parts.append(f"M {_fmt_pt(cx)} {_fmt_pt(cy - tick_out)} L {_fmt_pt(cx)} {_fmt_pt(cy - tick_in)}")
        pen_parts.append(f"M {_fmt_pt(cx)} {_fmt_pt(cy + tick_in)} L {_fmt_pt(cx)} {_fmt_pt(cy + tick_out)}")

    # 10.0 mm physical vernier scale bar at x in [77..87], y=87.5 with 1.0 mm ticks (>= 6 mm clear of all cuts)
    vx0, vy = 77.0, 87.5
    pen_parts.append(f"M {_fmt_pt(vx0)} {_fmt_pt(vy)} L {_fmt_pt(vx0 + 10.0)} {_fmt_pt(vy)}")
    for mm_i in range(11):
        tx = vx0 + float(mm_i)
        half_th = 2.0 if (mm_i % 5 == 0) else 1.1
        pen_parts.append(f"M {_fmt_pt(tx)} {_fmt_pt(vy - half_th)} L {_fmt_pt(tx)} {_fmt_pt(vy + half_th)}")

    meta = {
        "name": "Zone 7: Pen-to-Blade Registration Targets & Vernier Rule",
        "target_centers_mm": [[cx, cy] for cx, cy in centers],
        "cut_bore_diameter_mm": 6.00,
        "pen_ring_diameter_mm": 8.40,
        "pen_radial_clearance_mm": 1.20,
        "vernier_bbox_mm": [vx0, vy - 2.0, vx0 + 10.0, vy + 2.0],
        "bbox_mm": [14.0, 81.5, 87.0, 93.5],
    }
    return holes, " ".join(pen_parts), meta


def build_calibration_coupon_spec(
    *,
    include_pen_registration: bool = False,
    cut_hex: str = DEFAULT_COUPON_HEX,
    pen_hex: str = DEFAULT_PEN_HEX,
) -> Dict[str, Any]:
    """Build the 4x4 in (101.6x101.6 mm) calibration coupon SVG string and structured zone telemetry."""
    cut_hex_norm = "#" + str(cut_hex).strip().lstrip("#").upper()
    pen_name, snapped_pen_hex = snap_to_joy_xtra_pen_hex(pen_hex)
    pen_hex_clean = snapped_pen_hex.lstrip("#").upper()

    z2_holes, z2_meta = _zone2_peel_ladder_holes()
    z3_holes, z3_meta = _zone3_acute_tear_stars()
    z4_holes, z4_meta = _zone4_window_grid()
    z5_holes, z5_meta = _zone5_eyelet_and_pinholes()
    z6_holes, z6_meta = _zone6_typography_and_scurve()
    z7_holes, pen_d_str, z7_meta = _zone7_registration_targets_and_pen()

    # CRITICAL: Strict inner-holes-BEFORE-outer-contour order, every hole negative area, outer positive area
    all_holes = z2_holes + z3_holes + z4_holes + z5_holes + z6_holes + z7_holes
    outer_pts = _outer_calibration_frame_pts_mm()
    outer_d, outer_area = _polygon_ring_d_pt(outer_pts, want_positive_area=True)

    for idx, (_hd, h_area) in enumerate(all_holes):
        if h_area >= 0.0:
            raise AssertionError(f"Interior hole #{idx} has non-negative signed area {h_area}")
    if outer_area <= 0.0:
        raise AssertionError(f"Outer perimeter has non-positive signed area {outer_area}")

    cut_d_str = " ".join([hd for hd, _ in all_holes] + [outer_d])
    base_id = "L00_Calibration_Coupon"

    if include_pen_registration:
        group_id = f"{base_id}_PenGroup"
        cut_id = f"{base_id}_Cut"
        pen_id = f"{base_id}_Pen_{pen_hex_clean}"
        body = "\n".join([
            f'  <g id="{group_id}" cricut:displayName="{_cricut_attr_val(group_id)}" '
            f'cricut:graphicContainerSubtypeName="{_cricut_attr_val("AttachedGraphic")}">',
            f'    <g id="{cut_id}">',
            f'      <path fill="{cut_hex_norm}" fill-rule="nonzero" d="{cut_d_str}" '
            f'cricut:layerName="{_cricut_attr_val(cut_id)}" '
            f'cricut:layerOutputType="{_cricut_attr_val("Cut")}" '
            f'cricut:originalOutputType="{_cricut_attr_val("Cut")}" '
            f'cricut:layerFillColorOriginal="{_cricut_attr_val(cut_hex_norm)}"/>',
            "    </g>",
            f'    <g id="{pen_id}" data-operation="draw" data-host-layer="{cut_id}">',
            f'      <path fill="none" stroke="{snapped_pen_hex}" stroke-width="{JOY_XTRA_FINE_PEN_WIDTH_PT}" '
            f'stroke-linecap="round" stroke-linejoin="round" d="{pen_d_str}" '
            f'cricut:layerName="{_cricut_attr_val(pen_id)}" '
            f'cricut:layerOutputType="{_cricut_attr_val("Draw")}" '
            f'cricut:originalOutputType="{_cricut_attr_val("Draw")}" '
            f'cricut:layerFillColorOriginal="{_cricut_attr_val(snapped_pen_hex)}"/>',
            "    </g>",
            "  </g>",
        ])
    else:
        body = (
            f'  <g id="{base_id}">'
            f'<path fill="{cut_hex_norm}" fill-rule="nonzero" d="{cut_d_str}" '
            f'cricut:layerName="{_cricut_attr_val(base_id)}" '
            f'cricut:layerOutputType="{_cricut_attr_val("Cut")}" '
            f'cricut:originalOutputType="{_cricut_attr_val("Cut")}" '
            f'cricut:layerFillColorOriginal="{_cricut_attr_val(cut_hex_norm)}"/>'
            f"</g>"
        )

    svg_text = (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:cricut="{CRICUT_SVG_NS}" '
        f'width="{COUPON_W_MM:.4f}mm" height="{COUPON_H_MM:.4f}mm" '
        f'viewBox="0 0 {COUPON_VIEWBOX_W_PT:.4f} {COUPON_VIEWBOX_H_PT:.4f}">\n'
        f"{body}\n"
        f"</svg>\n"
    )

    z1_meta = {
        "name": "Zone 1: Dual-Datum Outer Calibration Frame & 50.0 mm Notches",
        "caliper_frame_mm": [0.80, 0.80, 100.80, 100.80],
        "outer_datum_mm": [0.0, 0.0, COUPON_W_MM, COUPON_H_MM],
        "notch_positions_mm": [25.80, 75.80],
        "notch_pitch_mm": NOTCH_PITCH_MM,
    }
    return {
        "svg_text": svg_text,
        "svg_bytes": len(svg_text.encode("utf-8")),
        "w_mm": COUPON_W_MM,
        "h_mm": COUPON_H_MM,
        "viewbox_w_pt": COUPON_VIEWBOX_W_PT,
        "viewbox_h_pt": COUPON_VIEWBOX_H_PT,
        "caliper_bar_mm": CALIPER_FRAME_MM,
        "notch_pitch_mm": NOTCH_PITCH_MM,
        "include_pen_registration": bool(include_pen_registration),
        "cut_hex": cut_hex_norm,
        "pen_hex": snapped_pen_hex if include_pen_registration else None,
        "pen_name": pen_name if include_pen_registration else None,
        "pen_stroke_width_pt": JOY_XTRA_FINE_PEN_WIDTH_PT if include_pen_registration else None,
        "hole_count": len(all_holes),
        "subpath_count": len(all_holes) + 1,
        "inner_before_outer": True,
        "opposite_winding": True,
        "zones": [z1_meta, z2_meta, z3_meta, z4_meta, z5_meta, z6_meta, z7_meta],
    }


def generate_calibration_coupon_svg(
    out_svg_path: Union[str, Path],
    *,
    include_pen_registration: bool = False,
    cut_hex: str = DEFAULT_COUPON_HEX,
    pen_hex: str = DEFAULT_PEN_HEX,
) -> Dict[str, Any]:
    """Generate and write the Joy Xtra Stage-1 calibration coupon SVG to disk, returning metadata."""
    spec = build_calibration_coupon_spec(
        include_pen_registration=include_pen_registration,
        cut_hex=cut_hex,
        pen_hex=pen_hex,
    )
    out_path = Path(out_svg_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(spec["svg_text"], encoding="utf-8")
    result = {k: v for k, v in spec.items() if k != "svg_text"}
    result["svg_path"] = str(out_path.resolve())
    result["mm_per_pt"] = MM_PER_PT
    return result
