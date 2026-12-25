"""Synthesizes deterministic, single-piece (max_pieces == 1), drag-blade-safe cubic-Bezier texture overlays and hole cutouts directly inside caller-supplied region masks and lift/KB budgets."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.ops import unary_union

VALID_TEXTURE_OPS: Tuple[str, ...] = (
    "wave_lattice",
    "aurora_comb",
    "evergreen_bough",
    "snow_terrace",
    "arch_logs",
    "arch_mullions",
    "arch_pickets",
    "smoke_curl",
)

_TEXTURE_OP_ALIASES: Dict[str, str] = {
    "wave_lattice": "wave_lattice",
    "braided_wave": "wave_lattice",
    "river_lattice": "wave_lattice",
    "water_lattice": "wave_lattice",
    "aurora_comb": "aurora_comb",
    "flame_comb": "aurora_comb",
    "evergreen_bough": "evergreen_bough",
    "pine_terrace": "evergreen_bough",
    "snow_terrace": "snow_terrace",
    "contour_terrace": "snow_terrace",
    "arch_logs": "arch_logs",
    "log_slats": "arch_logs",
    "arch_mullions": "arch_mullions",
    "mullion_windows": "arch_mullions",
    "arch_pickets": "arch_pickets",
    "porch_pickets": "arch_pickets",
    "smoke_curl": "smoke_curl",
    "chimney_smoke": "smoke_curl",
}


def normalize_texture_op(raw_op: Optional[str]) -> Optional[str]:
    """Normalize a plane texture_op token into VALID_TEXTURE_OPS or None."""
    if not raw_op:
        return None
    tok = str(raw_op).strip().lower().replace("-", "_").replace(" ", "_")
    return _TEXTURE_OP_ALIASES.get(tok)


def min_web_mm_for_finish(paper_finish: Optional[str] = None) -> float:
    """Return physical Joy Xtra minimum web width (mm) scoped by paper finish."""
    fin = str(paper_finish or "matte").strip().lower()
    if fin == "glitter":
        return 1.38
    return 1.16


def mask_to_shapely_geom_mm(
    mask_bool: np.ndarray,
    w_mm: float,
    h_mm: float,
    *,
    simplify_mm: float = 0.18,
    min_area_mm2: float = 1.5,
) -> Any:
    """Convert a 2D boolean mask into a clean millimeter Shapely Polygon/MultiPolygon."""
    m = np.asarray(mask_bool, dtype=bool)
    if m.ndim != 2 or not np.any(m):
        return Polygon()
    H, W = m.shape
    sx = float(w_mm) / float(max(W, 1))
    sy = float(h_mm) / float(max(H, 1))
    u8 = m.astype(np.uint8)
    contours, hierarchy = cv2.findContours(u8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return Polygon()
    hier = hierarchy[0]
    polys: List[Polygon] = []
    for idx, cnt in enumerate(contours):
        if hier[idx][3] != -1 or len(cnt) < 3:
            continue
        ext = [(float(pt[0][0]) * sx, float(pt[0][1]) * sy) for pt in cnt]
        holes: List[List[Tuple[float, float]]] = []
        child = int(hier[idx][2])
        while child != -1:
            if len(contours[child]) >= 3:
                h_pts = [(float(pt[0][0]) * sx, float(pt[0][1]) * sy) for pt in contours[child]]
                if len(h_pts) >= 3:
                    holes.append(h_pts)
            child = int(hier[child][0])
        try:
            p = Polygon(ext, holes)
            if not p.is_valid:
                p = p.buffer(0)
            if p.is_empty:
                continue
            parts = [p] if isinstance(p, Polygon) else [g for g in getattr(p, "geoms", ()) if isinstance(g, Polygon)]
            for gp in parts:
                if gp.area >= min_area_mm2:
                    if simplify_mm > 0.0:
                        gp = gp.simplify(float(simplify_mm), preserve_topology=True)
                        if not gp.is_valid:
                            gp = gp.buffer(0)
                    if isinstance(gp, Polygon) and not gp.is_empty and gp.area >= min_area_mm2:
                        polys.append(gp)
        except Exception:
            continue
    if not polys:
        return Polygon()
    geom = unary_union(polys)
    if not geom.is_valid:
        geom = geom.buffer(0)
    return geom


def geom_to_rings_mm(geom_mm: Any, min_poly_area_mm2: float = 0.5, simplify_mm: float = 0.15) -> List[Dict[str, Any]]:
    """Extract millimeter exterior/hole rings from a Shapely geometry."""
    if geom_mm is None or geom_mm.is_empty:
        return []
    polys = [geom_mm] if isinstance(geom_mm, Polygon) else [g for g in getattr(geom_mm, "geoms", ()) if isinstance(g, Polygon)]
    rings: List[Dict[str, Any]] = []
    for p in polys:
        if p.is_empty or p.area < float(min_poly_area_mm2):
            continue
        ps = p
        if float(simplify_mm) > 0.0 and (
            len(p.exterior.coords) > 48 or any(len(h.coords) > 36 for h in p.interiors)
        ):
            cand_s = p.simplify(float(simplify_mm), preserve_topology=True)
            if isinstance(cand_s, Polygon) and not cand_s.is_empty and cand_s.area >= float(min_poly_area_mm2):
                ps = cand_s
        rings.append({
            "exterior": [(round(float(x), 3), round(float(y), 3)) for x, y in ps.exterior.coords],
            "holes": [
                [(round(float(x), 3), round(float(y), 3)) for x, y in h.coords]
                for h in ps.interiors
                if Polygon(h).area >= 1.2
            ],
        })
    return rings


def _estimate_svg_kb_and_holes(rings_mm: Sequence[Dict[str, Any]]) -> Tuple[int, float]:
    """Estimate compiled cubic-SVG footprint (KB) and interior hole count directly from rings_mm."""
    hole_cnt = 0
    vertex_cnt = 0
    for poly_rec in rings_mm:
        ext = poly_rec.get("exterior") or []
        vertex_cnt += len(ext)
        holes = poly_rec.get("holes") or []
        hole_cnt += len(holes)
        for h in holes:
            vertex_cnt += len(h)
    # Empirical upper bound for cubic Bezier serialization (~26 bytes per fitted node + headers)
    est_kb = (vertex_cnt * 28.0 + 1800.0) / 1024.0
    return int(hole_cnt), round(float(est_kb), 2)


def _keep_largest_single_polygon(geom_mm: Any) -> Any:
    """Ensure strictly max_pieces == 1 by retaining the largest valid polygon component."""
    if geom_mm is None or geom_mm.is_empty:
        return Polygon()
    if isinstance(geom_mm, Polygon):
        return geom_mm
    polys = [g for g in getattr(geom_mm, "geoms", ()) if isinstance(g, Polygon) and not g.is_empty]
    if not polys:
        return Polygon()
    return max(polys, key=lambda g: float(g.area))


def _round_cusps_mm(geom_mm: Any, fillet_r_mm: float = 0.38) -> Any:
    """Apply smooth positive/negative rounded offset cusp filleting (>= 0.35 mm radius) preserving single-piece topology."""
    if geom_mm is None or geom_mm.is_empty:
        return Polygon()
    r = max(0.35, float(fillet_r_mm))
    try:
        g = geom_mm.buffer(-r, join_style=1, quad_segs=6).buffer(r, join_style=1, quad_segs=6)
        if not g.is_valid:
            g = g.buffer(0)
        return g
    except Exception:
        return geom_mm


def _build_wave_lattice_cutouts(
    bounds: Tuple[float, float, float, float],
    min_web_mm: float,
    pitch_scale: float = 1.0,
    phase_offset: float = 0.0,
) -> Any:
    """Synthesize braided sinusoidal wave lens cutouts forming continuous welded wave ribbons."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    if bw < 14.0 or bh < 8.0:
        return Polygon()

    # Wave wavelength & row spacing sized so mid-span webs comfortably exceed min_web_mm
    wavelength = max(14.0, min(32.0, bw * 0.20) * float(pitch_scale))
    row_pitch = max(3.6 * min_web_mm, 4.4 * float(pitch_scale))
    amp = max(1.4, min(0.38 * row_pitch, 2.8))
    ribbon_half_w = max(0.58 * min_web_mm, 0.72)

    n_rows = max(2, int(bh / row_pitch))
    n_rows = min(n_rows, 14)
    step_y = bh / float(n_rows + 1)

    # Build continuous sinusoidal divider strands spanning slightly past region X bounds
    strand_geoms: List[Any] = []
    n_samples = max(24, min(48, int(bw / 3.0)))
    xs = np.linspace(x0 - 2.0, x1 + 2.0, n_samples)
    for r_i in range(1, n_rows + 1):
        yc = y0 + r_i * step_y
        ph = float(phase_offset) + (math.pi if (r_i % 2 == 1) else 0.0)
        pts = [
            (float(xv), float(yc + amp * math.sin(2.0 * math.pi * (xv - x0) / wavelength + ph)))
            for xv in xs
        ]
        line = LineString(pts)
        strand_geoms.append(line.buffer(ribbon_half_w, cap_style=1, join_style=1, quad_segs=3))

    # Add staggered vertical/diagonal bridge tie-bars so wave ribbons braid into a 1-piece mesh
    bridge_half_w = max(0.58 * min_web_mm, 0.68)
    for r_i in range(1, n_rows):
        yc0 = y0 + r_i * step_y
        yc1 = y0 + (r_i + 1) * step_y
        x_start = x0 + (0.25 if (r_i % 2 == 0) else 0.75) * wavelength
        xv = x_start
        while xv < x1 - 4.0:
            line = LineString([(float(xv), float(yc0)), (float(xv), float(yc1))])
            strand_geoms.append(line.buffer(bridge_half_w, cap_style=1, join_style=1, quad_segs=3))
            xv += wavelength

    web_union = unary_union(strand_geoms)
    inset_box = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]).buffer(-max(1.8, 1.4 * min_web_mm), join_style=1)
    if inset_box.is_empty:
        return Polygon()
    raw_holes = inset_box.difference(web_union)
    # Round cusp corners >= 0.35 mm and drop tiny specks < 7.5 mm^2
    filleted = raw_holes.buffer(-0.42, join_style=1, quad_segs=3).buffer(0.42, join_style=1, quad_segs=3)
    parts = [filleted] if isinstance(filleted, Polygon) else list(getattr(filleted, "geoms", ()))
    clean_holes = [p for p in parts if isinstance(p, Polygon) and not p.is_empty and p.area >= 7.5]
    return unary_union(clean_holes) if clean_holes else Polygon()


def _build_aurora_comb_cutouts(
    bounds: Tuple[float, float, float, float],
    min_web_mm: float,
    pitch_scale: float = 1.0,
    phase_offset: float = 0.0,
) -> Any:
    """Synthesize smooth curved flame-comb cutout slots along an aurora ribbon band (R >= 0.35 mm cusps)."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    if bw < 16.0 or bh < 10.0:
        return Polygon()

    # Spaced flame notches curving smoothly across the ribbon span without overlapping adjacent slots
    tooth_half_w = max(0.72 * min_web_mm, 0.88)
    pitch_x = max(4.0 * min_web_mm, 4.8 * float(pitch_scale))
    cut_half_w = min(
        max(0.45 * pitch_x - tooth_half_w, 0.85),
        max(0.75, 0.50 * pitch_x - tooth_half_w),
    )
    if cut_half_w < 0.78:
        cut_half_w = 0.78
        pitch_x = 2.0 * (tooth_half_w + cut_half_w)

    cut_shapes: List[Any] = []
    xv = x0 + 0.55 * pitch_x
    idx = 0
    max_lean = 0.20 * pitch_x
    while xv < x1 - 0.55 * pitch_x:
        t = (xv - x0) / max(bw, 1.0)
        wave_y = 0.14 * bh * math.sin(2.0 * math.pi * t + float(phase_offset))
        cy_top = y0 + 0.22 * bh + wave_y
        cy_bot = y1 - 0.22 * bh + wave_y * 0.6
        if cy_bot - cy_top >= 3.5:
            raw_lean = 0.06 * bh * math.cos(2.0 * math.pi * t + float(phase_offset))
            lean = max(-max_lean, min(max_lean, raw_lean))
            mid_y = 0.5 * (cy_top + cy_bot)
            spine = LineString([(xv, cy_top), (xv + lean, mid_y), (xv + 0.4 * lean, cy_bot)])
            slot = spine.buffer(cut_half_w, cap_style=1, join_style=1, quad_segs=3)
            cut_shapes.append(slot)
        xv += pitch_x
        idx += 1

    if not cut_shapes:
        return Polygon()
    cuts = unary_union(cut_shapes)
    inset_box = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]).buffer(-max(1.8, 1.45 * min_web_mm), join_style=1)
    if inset_box.is_empty:
        return Polygon()
    return cuts.intersection(inset_box)


def _build_terrace_contour_cutouts(
    bounds: Tuple[float, float, float, float],
    min_web_mm: float,
    pitch_scale: float = 1.0,
    is_snow: bool = True,
) -> Any:
    """Synthesize smooth horizontal/arched stepped contour terrace slots for snowbanks or evergreen boughs."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    if bw < 14.0 or bh < 10.0:
        return Polygon()

    step_y = max(3.6 * min_web_mm, (5.2 if is_snow else 4.6) * float(pitch_scale))
    slot_half_h = max(0.75, 0.28 * step_y)
    gap_x = max(2.2 * min_web_mm, 3.0)
    n_rows = max(1, min(6, int(bh / step_y) - 1))

    slots: List[Any] = []
    for r in range(1, n_rows + 1):
        yc = y0 + (r * bh) / float(n_rows + 1)
        seg_w = min(bw * 0.42, max(12.0, bw * 0.28))
        xc = x0 + max(2.4, 1.6 * min_web_mm) + (0.35 * seg_w if (r % 2 == 1) else 0.0)
        while xc + 6.5 < x1 - max(2.4, 1.6 * min_web_mm):
            xe = min(x1 - max(2.4, 1.6 * min_web_mm), xc + seg_w)
            if xe - xc >= 6.0:
                xs = np.linspace(xc, xe, 12)
                arc_h = (1.2 if is_snow else -1.1) * math.sin(math.pi * 0.5)
                pts = [(float(xx), float(yc + arc_h * math.sin(math.pi * (xx - xc) / max(xe - xc, 1.0)))) for xx in xs]
                slots.append(LineString(pts).buffer(slot_half_h, cap_style=1, join_style=1, quad_segs=5))
            xc = xe + gap_x

    return unary_union(slots) if slots else Polygon()


def _build_arch_logs_cutouts(
    bounds: Tuple[float, float, float, float],
    min_web_mm: float,
    pitch_scale: float = 1.0,
) -> Any:
    """Synthesize notched horizontal cabin log grooves with rounded caps and crisp structural margin."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    if bw < 10.0 or bh < 8.0:
        return Polygon()

    margin_x = max(2.2, 1.5 * min_web_mm)
    margin_y = max(2.0, 1.4 * min_web_mm)
    if (x1 - x0) <= 2.0 * margin_x + 4.0 or (y1 - y0) <= 2.0 * margin_y + 3.0:
        return Polygon()

    slot_half_h = 0.62
    pitch_y = max(2.6 * min_web_mm + 2.0 * slot_half_h, 3.6 * float(pitch_scale))
    n_logs = max(2, min(7, int((bh - 2.0 * margin_y) / pitch_y)))
    slots: List[Any] = []
    for i in range(n_logs):
        yc = y0 + margin_y + (i + 0.5) * (bh - 2.0 * margin_y) / float(n_logs)
        line = LineString([(x0 + margin_x, yc), (x1 - margin_x, yc)])
        slots.append(line.buffer(slot_half_h, cap_style=1, join_style=1, quad_segs=4))
    return unary_union(slots) if slots else Polygon()


def _build_arch_mullions_cutouts(
    bounds: Tuple[float, float, float, float],
    min_web_mm: float,
) -> Any:
    """Synthesize 4-pane (+ cross-mullion) architectural window cutouts inside window bounds."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    bar_w = max(1.25, float(min_web_mm))
    min_pane = 2.6
    if bw < (2.0 * min_pane + bar_w + 3.2) or bh < (2.0 * min_pane + bar_w + 3.2):
        return Polygon()

    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    pad = max(1.8, 1.3 * min_web_mm)
    ix0, iy0, ix1, iy1 = x0 + pad, y0 + pad, x1 - pad, y1 - pad
    hb = 0.5 * bar_w
    panes = [
        (ix0, iy0, cx - hb, cy - hb),
        (cx + hb, iy0, ix1, cy - hb),
        (ix0, cy + hb, cx - hb, iy1),
        (cx + hb, cy + hb, ix1, iy1),
    ]
    geoms: List[Any] = []
    r_corn = 0.40
    for px0, py0, px1, py1 in panes:
        if (px1 - px0) >= min_pane and (py1 - py0) >= min_pane:
            rect = Polygon([(px0, py0), (px1, py0), (px1, py1), (px0, py1)])
            fil = rect.buffer(-r_corn, join_style=1, quad_segs=4).buffer(r_corn, join_style=1, quad_segs=4)
            if not fil.is_empty:
                geoms.append(fil)
    return unary_union(geoms) if geoms else Polygon()


def _build_arch_pickets_cutouts(
    bounds: Tuple[float, float, float, float],
    min_web_mm: float,
    pitch_scale: float = 1.0,
) -> Any:
    """Synthesize vertical porch railing cutouts leaving sturdy >= min_web_mm balusters and rails."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    if bw < 12.0 or bh < 8.0:
        return Polygon()

    rail_pad_y = max(1.8, 1.35 * min_web_mm)
    post_pad_x = max(2.2, 1.5 * min_web_mm)
    if (y1 - y0) <= 2.0 * rail_pad_y + 3.0 or (x1 - x0) <= 2.0 * post_pad_x + 4.0:
        return Polygon()

    picket_w = max(1.30, float(min_web_mm))
    slot_w = max(2.2, 2.5 * float(pitch_scale))
    pitch_x = picket_w + slot_w
    avail_w = (x1 - post_pad_x) - (x0 + post_pad_x)
    n_slots = max(2, min(10, int((avail_w + picket_w) / pitch_x)))
    actual_pitch = (avail_w + picket_w) / float(n_slots)
    actual_slot_w = max(1.6, actual_pitch - picket_w)

    slots: List[Any] = []
    r_corn = 0.42
    for i in range(n_slots):
        sx0 = x0 + post_pad_x + i * actual_pitch
        sx1 = sx0 + actual_slot_w
        if sx1 - sx0 >= 1.5:
            rect = Polygon([(sx0, y0 + rail_pad_y), (sx1, y0 + rail_pad_y), (sx1, y1 - rail_pad_y), (sx0, y1 - rail_pad_y)])
            fil = rect.buffer(-r_corn, join_style=1, quad_segs=4).buffer(r_corn, join_style=1, quad_segs=4)
            if not fil.is_empty:
                slots.append(fil)
    return unary_union(slots) if slots else Polygon()


def _build_smoke_curl_ribbon(
    bounds: Tuple[float, float, float, float],
    min_web_mm: float,
) -> Any:
    """Synthesize a smooth continuous S-curve smoke ribbon anchored to the bottom of bounds (chimney top)."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    if bh < 6.0:
        return Polygon()
    cx = 0.5 * (x0 + x1)
    sway = max(2.0, min(0.35 * bw, 5.5))
    half_w = max(0.65, 0.55 * float(min_web_mm))
    ts = np.linspace(0.0, 1.0, 28)
    pts = [
        (float(cx + sway * math.sin(1.65 * math.pi * t)), float(y1 - t * bh))
        for t in ts
    ]
    return LineString(pts).buffer(half_w, cap_style=1, join_style=1, quad_segs=5)


def synthesize_contour_lattice_overlay(
    texture_op: Optional[str],
    host_geom_mm: Any,
    *,
    region_mask: Optional[np.ndarray] = None,
    w_mm: float = 203.2,
    h_mm: float = 203.2,
    paper_finish: Optional[str] = "matte",
    max_holes: int = 48,
    max_svg_kb: float = 45.0,
    phase_offset: float = 0.0,
) -> Dict[str, Any]:
    """Synthesize single-piece procedural texture cutouts/overlays inside host_geom_mm within Joy Xtra lift/KB caps."""
    norm_op = normalize_texture_op(texture_op)
    min_web = min_web_mm_for_finish(paper_finish)
    if norm_op is None or host_geom_mm is None or host_geom_mm.is_empty:
        rings = geom_to_rings_mm(host_geom_mm)
        hc, kb = _estimate_svg_kb_and_holes(rings)
        return {
            "geom_mm": host_geom_mm if host_geom_mm is not None else Polygon(),
            "rings_mm": rings,
            "hole_count": hc,
            "est_svg_kb": kb,
            "max_pieces": 1 if rings else 0,
            "min_web_mm": min_web,
            "coarsened": False,
            "texture_op": norm_op,
        }

    if region_mask is not None and np.any(region_mask):
        region_geom = mask_to_shapely_geom_mm(region_mask, w_mm, h_mm, simplify_mm=0.22)
        if region_geom.is_empty:
            region_geom = host_geom_mm
    else:
        region_geom = host_geom_mm

    target_geom = region_geom.intersection(host_geom_mm)
    if target_geom.is_empty:
        target_geom = host_geom_mm
    bounds = tuple(float(v) for v in target_geom.bounds)

    # Try normal pitch, then auto-coarsen when hole_count > max_holes, est_svg_kb > max_svg_kb, or 5-ppm raster breaks single-CC
    best_geom = host_geom_mm
    coarsened = False
    r5_w = max(16, int(round(float(w_mm) * 5.0)))
    r5_h = max(16, int(round(float(h_mm) * 5.0)))
    for pass_idx, pitch_scale in enumerate((1.0, 1.42, 1.85, 2.35)):
        min_web_build = max(float(min_web), 1.32 if float(min_web) < 1.30 else 1.46)
        if norm_op == "wave_lattice":
            cut_raw = _build_wave_lattice_cutouts(bounds, min_web_build, pitch_scale=pitch_scale, phase_offset=phase_offset)
        elif norm_op == "aurora_comb":
            cut_raw = _build_aurora_comb_cutouts(bounds, min_web_build, pitch_scale=pitch_scale, phase_offset=phase_offset)
        elif norm_op in ("evergreen_bough", "snow_terrace"):
            cut_raw = _build_terrace_contour_cutouts(bounds, min_web_build, pitch_scale=pitch_scale, is_snow=(norm_op == "snow_terrace"))
        elif norm_op == "arch_logs":
            cut_raw = _build_arch_logs_cutouts(bounds, min_web_build, pitch_scale=pitch_scale)
        elif norm_op == "arch_mullions":
            cut_raw = _build_arch_mullions_cutouts(bounds, min_web_build)
        elif norm_op == "arch_pickets":
            cut_raw = _build_arch_pickets_cutouts(bounds, min_web_build, pitch_scale=pitch_scale)
        else:  # smoke_curl
            smoke_rib = _build_smoke_curl_ribbon(bounds, min_web_build)
            cand_smoke = unary_union([host_geom_mm, smoke_rib]).intersection(
                Polygon([(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)])
            )
            best_geom = _keep_largest_single_polygon(_round_cusps_mm(cand_smoke, 0.36))
            break

        # Keep an unbroken outer structural margin inside host_geom_mm (and curved region_mask) so cuts never sever the piece!
        safe_inner = host_geom_mm.buffer(-max(1.85, 1.50 * min_web_build), join_style=1)
        if region_mask is not None and np.any(region_mask):
            reg_safe = target_geom.buffer(-1.0, join_style=1)
            if not reg_safe.is_empty:
                safe_inner = safe_inner.intersection(reg_safe)
        if safe_inner.is_empty or cut_raw.is_empty:
            best_geom = _keep_largest_single_polygon(host_geom_mm)
            break

        cuts = cut_raw.intersection(safe_inner)
        if cuts.is_empty:
            best_geom = _keep_largest_single_polygon(host_geom_mm)
            break
        # Drop tiny < 4.5 mm^2 cut slivers that leave sub-cuttable confetti webs or Potrace fragments
        cut_parts = [cuts] if isinstance(cuts, Polygon) else list(getattr(cuts, "geoms", ()))
        clean_cuts = [cp for cp in cut_parts if isinstance(cp, Polygon) and not cp.is_empty and cp.area >= 4.5]
        if not clean_cuts:
            best_geom = _keep_largest_single_polygon(host_geom_mm)
            break
        cuts = unary_union(clean_cuts)

        cand = host_geom_mm.difference(cuts)
        if not cand.is_valid:
            cand = cand.buffer(0)
        # Ensure min_web_mm structural webs via smooth open/re-dilate check
        r_half = 0.50 * min_web
        er = cand.buffer(-r_half, join_style=1)
        if er.is_empty:
            continue
        er_polys = [er] if isinstance(er, Polygon) else [g for g in getattr(er, "geoms", ()) if isinstance(g, Polygon) and g.area >= 0.35]
        if len(er_polys) > 1 and pass_idx < 3:
            coarsened = True
            continue
        cand_single = _keep_largest_single_polygon(cand)
        rings_c = geom_to_rings_mm(cand_single)
        # Also verify 5-ppm raster single-CC integrity so downstream Potrace/mat-peel never creates micro confetti
        mc5 = np.zeros((r5_h, r5_w), dtype=np.uint8)
        for rd5 in rings_c:
            e5 = np.rint(np.array(rd5["exterior"], dtype=np.float64) * 5.0).astype(np.int32)
            if len(e5) >= 3:
                cv2.fillPoly(mc5, [e5], 1)
            for h5 in rd5.get("holes") or []:
                hp5 = np.rint(np.array(h5, dtype=np.float64) * 5.0).astype(np.int32)
                if len(hp5) >= 3:
                    cv2.fillPoly(mc5, [hp5], 0)
        n_cc5 = int(cv2.connectedComponents(mc5, connectivity=8)[0] - 1) if mc5.any() else 0
        if n_cc5 > 1 and pass_idx < 3:
            coarsened = True
            continue
        hc, kb = _estimate_svg_kb_and_holes(rings_c)
        best_geom = cand_single
        if hc <= int(max_holes) and kb <= float(max_svg_kb) and n_cc5 <= 1:
            break
        coarsened = True

    final_geom = _keep_largest_single_polygon(best_geom)
    final_rings = geom_to_rings_mm(final_geom)
    hc_fin, kb_fin = _estimate_svg_kb_and_holes(final_rings)
    return {
        "geom_mm": final_geom,
        "rings_mm": final_rings,
        "hole_count": hc_fin,
        "est_svg_kb": kb_fin,
        "max_pieces": 1 if final_rings else 0,
        "min_web_mm": min_web,
        "coarsened": bool(coarsened),
        "texture_op": norm_op,
    }
