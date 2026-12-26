"""Synthesizes deterministic, single-piece (max_pieces == 1), drag-blade-safe cubic-Bezier texture overlays and hole cutouts directly inside caller-supplied region masks and lift/KB budgets."""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from shapely import set_precision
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


def _count_vertices(geom_mm: Any) -> int:
    """Count total exterior and interior ring vertices in a Shapely geometry."""
    if geom_mm is None or geom_mm.is_empty:
        return 0
    polys = [geom_mm] if isinstance(geom_mm, Polygon) else [g for g in getattr(geom_mm, "geoms", ()) if isinstance(g, Polygon)]
    total = 0
    for p in polys:
        total += len(p.exterior.coords)
        for h in p.interiors:
            total += len(h.coords)
    return total


def _simplify_and_snap(geom_mm: Any, tol_mm: float = 0.14, grid_mm: float = 0.02) -> Any:
    """Simplify and precision-snap a Shapely geometry cleanly to prevent GEOS IntersectionAdder stalls."""
    if geom_mm is None or geom_mm.is_empty:
        return Polygon()
    g = geom_mm.simplify(float(tol_mm), preserve_topology=True) if float(tol_mm) > 0.0 else geom_mm
    if not g.is_valid:
        g = g.buffer(0)
    try:
        g = set_precision(g, float(grid_mm))
    except Exception:
        pass
    if not g.is_valid:
        g = g.buffer(0)
    return g


def _rasterize_geom_u8(geom_mm: Any, w_mm: float, h_mm: float, ppm: float) -> np.ndarray:
    """Rasterize a Shapely Polygon/MultiPolygon cleanly onto a (H, W) uint8 mask at ppm."""
    W = max(16, int(round(float(w_mm) * float(ppm))))
    H = max(16, int(round(float(h_mm) * float(ppm))))
    canvas = np.zeros((H, W), dtype=np.uint8)
    if geom_mm is None or geom_mm.is_empty:
        return canvas
    polys = [geom_mm] if isinstance(geom_mm, Polygon) else [g for g in getattr(geom_mm, "geoms", ()) if isinstance(g, Polygon)]
    sx = float(W) / max(float(w_mm), 1e-6)
    sy = float(H) / max(float(h_mm), 1e-6)
    for p in polys:
        if p.is_empty:
            continue
        ext_pts = np.rint(np.asarray(p.exterior.coords, dtype=np.float64) * np.array([sx, sy])).astype(np.int32)
        if len(ext_pts) >= 3:
            cv2.fillPoly(canvas, [ext_pts], 1)
        for h in p.interiors:
            h_pts = np.rint(np.asarray(h.coords, dtype=np.float64) * np.array([sx, sy])).astype(np.int32)
            if len(h_pts) >= 3:
                cv2.fillPoly(canvas, [h_pts], 0)
    return canvas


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
                    gp = _simplify_and_snap(gp, tol_mm=max(float(simplify_mm), 0.16), grid_mm=0.02)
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
                if Polygon(h).area >= 2.6 and not Polygon(h).buffer(-0.48, quad_segs=3).is_empty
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
        g_in = _simplify_and_snap(geom_mm, tol_mm=0.14) if _count_vertices(geom_mm) > 500 else geom_mm
        g = g_in.buffer(-r, join_style=1, quad_segs=2).buffer(r, join_style=1, quad_segs=2)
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
    channel_compact: bool = False,
) -> Any:
    """Synthesize staggered organic S-curve wave-ripple cutout lenses inside a water sheet (zero vertical fence posts)."""
    x0, y0, x1, y1 = bounds
    bw = x1 - x0
    bh = y1 - y0
    if bw < 14.0 or bh < 8.0:
        return Polygon()

    margin_x = max(2.0 if channel_compact else 2.4, (1.45 if channel_compact else 1.65) * float(min_web_mm))
    margin_y = max(2.0 if channel_compact else 2.4, (1.45 if channel_compact else 1.60) * float(min_web_mm))
    ix0, ix1 = x0 + margin_x, x1 - margin_x
    iy0, iy1 = y0 + margin_y, y1 - margin_y
    ibw = ix1 - ix0
    ibh = iy1 - iy0
    if ibw < 7.0 or ibh < 3.6:
        return Polygon()

    row_pitch = max((4.2 if channel_compact else 4.8) * float(min_web_mm), (5.8 if channel_compact else 6.6) * float(pitch_scale))
    n_rows = max(1, min(6 if channel_compact else 4, int(ibh / row_pitch)))
    actual_dy = ibh / float(n_rows)
    req_web = float(min_web_mm) + (0.45 if channel_compact else 0.55)
    # Guarantee actual_dy - 2*(amp + slot_half_h) >= req_web between rows AND margin_y + 0.5*actual_dy - (amp + slot_half_h) >= req_web at outer borders
    max_excursion = min(
        0.5 * max(1.4, actual_dy - req_web) if n_rows > 1 else 99.0,
        max(1.2, margin_y + 0.5 * actual_dy - req_web),
    )
    slot_half_h = max(0.75, min(1.25, 0.44 * max_excursion, 0.19 * row_pitch))
    amp = max(0.35, min(1.55, max_excursion - slot_half_h, 0.21 * row_pitch))
    gap_x = max((2.4 if channel_compact else 2.8) * float(min_web_mm), (3.2 if channel_compact else 3.8) * float(pitch_scale))
    seg_w = (
        min(max(8.5, ibw * 0.20), 18.5 * float(pitch_scale))
        if channel_compact
        else min(max(12.0, ibw * 0.34), 38.0 * float(pitch_scale))
    )
    max_cols = 5 if channel_compact else 3
    max_slots = 18 if channel_compact else 12
    min_span = 5.6 if channel_compact else 6.5

    slots: List[Any] = []
    for r_i in range(n_rows):
        yc = iy0 + ((r_i + 0.5) * ibh) / float(n_rows)
        stagger = (0.45 * (seg_w + gap_x)) if (r_i % 2 == 1) else 0.0
        xc = ix0 + stagger
        ph = float(phase_offset) + 0.85 * float(r_i)
        col_cnt = 0
        while xc + min_span <= ix1 and col_cnt < max_cols:
            xe = min(ix1, xc + seg_w)
            span = xe - xc
            if span >= min_span:
                ts = np.linspace(0.0, 1.0, 14)
                pts = [
                    (
                        float(xc + t * span),
                        float(yc + amp * math.sin(2.0 * math.pi * t + ph)),
                    )
                    for t in ts
                ]
                slot = LineString(pts).buffer(slot_half_h, cap_style=1, join_style=1, quad_segs=3)
                if not slot.is_empty and slot.area >= (4.2 if channel_compact else 5.5):
                    slots.append(slot)
                    col_cnt += 1
            xc = xe + gap_x
        if len(slots) >= max_slots:
            break

    if not slots:
        mid_y = 0.5 * (iy0 + iy1)
        span = max(6.5, min(ibw, 24.0))
        cx0 = 0.5 * (ix0 + ix1 - span)
        ts = np.linspace(0.0, 1.0, 12)
        pts = [(float(cx0 + t * span), float(mid_y + 0.9 * math.sin(2.0 * math.pi * t + float(phase_offset)))) for t in ts]
        fb_slot = LineString(pts).buffer(max(0.75, min(1.15, 0.25 * ibh)), cap_style=1, join_style=1, quad_segs=3)
        if not fb_slot.is_empty:
            slots.append(fb_slot)

    inset_box = Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]).buffer(-max(1.6, 1.35 * float(min_web_mm)), join_style=1, quad_segs=2)
    if inset_box.is_empty:
        return Polygon()
    cuts = _simplify_and_snap(unary_union(slots), tol_mm=0.06).intersection(inset_box)
    parts = [cuts] if isinstance(cuts, Polygon) else list(getattr(cuts, "geoms", ()))
    clean_holes = [p for p in parts if isinstance(p, Polygon) and not p.is_empty and p.area >= 4.5]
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
    max_slot_h = 14.0
    while xv < x1 - 0.55 * pitch_x:
        t = (xv - x0) / max(bw, 1.0)
        wave_y = 0.10 * min(bh, 40.0) * math.sin(2.0 * math.pi * t + float(phase_offset))
        cy_top = y0 + 0.22 * min(bh, 40.0) + wave_y
        cy_bot = min(y1 - 0.22 * min(bh, 40.0) + wave_y * 0.6, cy_top + max_slot_h)
        if cy_bot - cy_top >= 3.5:
            raw_lean = 0.06 * min(bh, 40.0) * math.cos(2.0 * math.pi * t + float(phase_offset))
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

    slot_half_h = 0.55
    body_y0 = y0 + max(margin_y, 0.44 * bh)
    avail_h = y1 - margin_y - body_y0
    if avail_h < 3.5:
        return Polygon()
    pitch_y = max(2.6 * min_web_mm + 2.0 * slot_half_h, 3.6 * float(pitch_scale))
    n_logs = max(2, min(5, int(avail_h / pitch_y)))
    slots: List[Any] = []
    for i in range(n_logs):
        yc = body_y0 + (i + 0.5) * avail_h / float(n_logs)
        line = LineString([(x0 + margin_x, yc), (x1 - margin_x, yc)])
        slots.append(line.buffer(slot_half_h, cap_style=1, join_style=1, quad_segs=3))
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

    host_fine = _simplify_and_snap(host_geom_mm, tol_mm=0.035) if _count_vertices(host_geom_mm) > 900 else host_geom_mm
    host_work = _simplify_and_snap(host_geom_mm, tol_mm=0.12) if _count_vertices(host_geom_mm) > 220 else host_geom_mm
    reg_work = _simplify_and_snap(region_geom, tol_mm=0.12) if _count_vertices(region_geom) > 220 else region_geom
    target_geom = reg_work if (reg_work is host_work or reg_work is host_geom_mm) else reg_work.intersection(host_work)
    if target_geom.is_empty:
        target_geom = host_work
    bounds = tuple(float(v) for v in target_geom.bounds)
    target_polys = (
        [target_geom]
        if isinstance(target_geom, Polygon)
        else [gp for gp in getattr(target_geom, "geoms", ()) if isinstance(gp, Polygon) and not gp.is_empty]
    )
    wave_fill_ratio = float(target_geom.area) / max((bounds[2] - bounds[0]) * (bounds[3] - bounds[1]), 1.0)
    is_channel_compact = wave_fill_ratio < 0.48

    # Precompute 8-ppm fast raster host & inner safe margin to avoid C++ GEOS IntersectionAdder hangs on >2,500 vertices
    use_raster_bool = _count_vertices(host_work) > 1200
    host_8_u8 = _rasterize_geom_u8(host_work, w_mm, h_mm, 8.0) if use_raster_bool else None

    # Try normal pitch, then auto-coarsen when hole_count > max_holes, est_svg_kb > max_svg_kb, or 5-ppm raster breaks single-CC
    best_geom = host_fine
    coarsened = False
    r5_w = max(16, int(round(float(w_mm) * 5.0)))
    r5_h = max(16, int(round(float(h_mm) * 5.0)))
    for pass_idx, pitch_scale in enumerate((1.0, 1.42, 1.85, 2.35)):
        min_web_build = max(float(min_web), 1.42 if float(min_web) < 1.30 else 1.54)
        if norm_op == "wave_lattice":
            cut_raw = _build_wave_lattice_cutouts(
                bounds,
                min_web_build,
                pitch_scale=pitch_scale,
                phase_offset=phase_offset,
                channel_compact=is_channel_compact,
            )
        elif norm_op in ("aurora_comb", "evergreen_bough", "snow_terrace", "arch_logs"):
            # Keep aurora curtains, snowdrifts, evergreen trees, and timber cabin walls free of choppy pill-slot
            # radiator grilles (contour stepping comes from smooth overlapping concentric tonal value-ramp sheets).
            best_geom = _keep_largest_single_polygon(host_fine)
            break
        elif norm_op == "arch_mullions":
            cut_raw = _build_arch_mullions_cutouts(bounds, min_web_build)
        elif norm_op == "arch_pickets":
            cut_raw = _build_arch_pickets_cutouts(bounds, min_web_build, pitch_scale=pitch_scale)
        else:  # smoke_curl
            bx0, by0, bx1, by1 = bounds
            # Only add a smoke ribbon when target bounds represent a compact localized chimney smoke motif
            if (bx1 - bx0) <= 0.35 * float(w_mm) and (by1 - by0) <= 0.35 * float(h_mm):
                smoke_rib = _build_smoke_curl_ribbon(bounds, min_web_build)
                cand_smoke = unary_union([host_fine, smoke_rib]).intersection(
                    Polygon([(0.0, 0.0), (w_mm, 0.0), (w_mm, h_mm), (0.0, h_mm)])
                )
                best_geom = _keep_largest_single_polygon(_round_cusps_mm(cand_smoke, 0.36))
            else:
                best_geom = _keep_largest_single_polygon(host_fine)
            break

        host_polys = [host_work] if isinstance(host_work, Polygon) else list(getattr(host_work, "geoms", ()))
        large_holes = [
            Polygon(h_ring)
            for hp in host_polys if isinstance(hp, Polygon)
            for h_ring in hp.interiors
            if Polygon(h_ring).area >= 10.0
        ]
        if norm_op == "evergreen_bough" and len(large_holes) >= 3:
            best_geom = _keep_largest_single_polygon(host_fine)
            break
        if norm_op == "snow_terrace":
            conv_s = float(getattr(target_geom.convex_hull, "area", 0.0) or 0.0)
            snow_sol = float(target_geom.area) / max(conv_s, 1e-6)
            if snow_sol < 0.30:
                best_geom = _keep_largest_single_polygon(host_fine)
                break
        if cut_raw.is_empty:
            best_geom = _keep_largest_single_polygon(host_fine)
            break

        total_v = _count_vertices(host_work) + _count_vertices(cut_raw)
        if use_raster_bool or total_v > 2500:
            h8 = host_8_u8 if host_8_u8 is not None else _rasterize_geom_u8(host_work, w_mm, h_mm, 8.0)
            margin_8 = max(2, int(round(max(1.85, 1.50 * min_web_build) * 8.0)))
            k_m8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin_8 + 1, 2 * margin_8 + 1))
            safe_8 = cv2.erode(h8, k_m8, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
            if region_mask is not None and np.any(region_mask):
                reg_8 = cv2.resize(region_mask.astype(np.uint8), (h8.shape[1], h8.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
                safe_8 &= (cv2.erode(reg_8.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))) > 0)
            if large_holes and norm_op in ("arch_logs", "evergreen_bough"):
                hole_8 = _rasterize_geom_u8(unary_union(large_holes), w_mm, h_mm, 8.0)
                k_h8 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (37, 37))
                safe_8 &= ~(cv2.dilate(hole_8, k_h8) > 0)
            cuts_8 = (_rasterize_geom_u8(cut_raw, w_mm, h_mm, 8.0) > 0) & safe_8
            if not cuts_8.any():
                best_geom = _keep_largest_single_polygon(host_work)
                break
            carved_8 = (h8 > 0) & (~cuts_8)
            cand = mask_to_shapely_geom_mm(carved_8, w_mm, h_mm, simplify_mm=0.16, min_area_mm2=8.0)
        else:
            # Keep an unbroken outer structural margin using fast quad_segs=2 boolean ops on small simplified polygons
            safe_inner = host_work.buffer(-max(1.85, 1.50 * min_web_build), join_style=1, quad_segs=2)
            if region_mask is not None and np.any(region_mask):
                reg_safe = target_geom.buffer(-1.0, join_style=1, quad_segs=2)
                if not reg_safe.is_empty:
                    safe_inner = safe_inner.intersection(reg_safe)
            if large_holes and norm_op in ("arch_logs", "evergreen_bough"):
                hole_keepouts = [lh.buffer(2.2, join_style=1, quad_segs=2) for lh in large_holes]
                if hole_keepouts:
                    safe_inner = safe_inner.difference(unary_union(hole_keepouts))
            if safe_inner.is_empty:
                best_geom = _keep_largest_single_polygon(host_work)
                break
            cut_simp = _simplify_and_snap(cut_raw, tol_mm=0.10) if _count_vertices(cut_raw) > 500 else cut_raw
            cuts = cut_simp.intersection(safe_inner)
            if cuts.is_empty:
                best_geom = _keep_largest_single_polygon(host_work)
                break
            cut_parts = [cuts] if isinstance(cuts, Polygon) else list(getattr(cuts, "geoms", ()))
            clean_cuts = [cp for cp in cut_parts if isinstance(cp, Polygon) and not cp.is_empty and cp.area >= (3.8 if is_channel_compact else 4.5)]
            if not clean_cuts:
                best_geom = _keep_largest_single_polygon(host_fine)
                break
            cuts = _simplify_and_snap(unary_union(clean_cuts), tol_mm=0.06)
            cand = host_fine.difference(cuts)
            if not cand.is_valid:
                cand = cand.buffer(0)

        cand_single = _keep_largest_single_polygon(cand)
        rings_c = geom_to_rings_mm(cand_single)
        # Fast 5-ppm raster single-CC + EDT min_web check (avoids slow GEOS negative buffer on complex meshes!)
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
        dt5 = cv2.distanceTransform(np.pad(mc5, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[1:-1, 1:-1] if mc5.any() else None
        if dt5 is not None:
            er5 = (dt5 >= (0.50 * (float(min_web) + 0.18) * 5.0)).astype(np.uint8)
            n_er5 = int(cv2.connectedComponents(er5, connectivity=8)[0] - 1) if er5.any() else 0
            if n_er5 > 1 and pass_idx < 3:
                coarsened = True
                continue
            # Also reject ring-pinch void merges (two interior holes or hole+exterior merging under min_web erosion)
            bg_b = np.pad((mc5 == 0).astype(np.uint8), 2, mode="constant", constant_values=1)
            bg_a = np.pad((er5 == 0).astype(np.uint8), 2, mode="constant", constant_values=1)
            n_vb, _, st_vb, _ = cv2.connectedComponentsWithStats(bg_b, connectivity=4)
            sig_vb = sum(1 for lb in range(1, n_vb) if int(st_vb[lb, cv2.CC_STAT_AREA]) >= 35)
            n_va, _, st_va, _ = cv2.connectedComponentsWithStats(bg_a, connectivity=4)
            sig_va = sum(1 for lb in range(1, n_va) if int(st_va[lb, cv2.CC_STAT_AREA]) >= 35)
            if sig_va < sig_vb:
                if pass_idx < 3:
                    coarsened = True
                    continue
                # Even on final pass, fall back cleanly to host_fine rather than emitting a ring-pinch tear
                best_geom = _keep_largest_single_polygon(host_fine)
                break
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
