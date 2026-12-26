"""Own 10-point physical Joy Xtra manufacturing certification and CriCanvas.wasm verification."""
from __future__ import annotations

import inspect
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes

from contracts import (
    CONTOUR_MATTE_MIN_PEEL_NECK_MM,
    DEFAULT_ADHESIVE_SHEET_THICKNESS_MM,
    DEFAULT_FLUSH_SHEET_THICKNESS_MM,
    DEFAULT_ZONE_FOAM_MM,
    GLITTER_MIN_PEEL_NECK_MM,
    MAX_LAYERS,
    MAX_STACK_HEIGHT_MM,
    MM_PER_PT,
    PUNCTUATION_MIN_DOT_AREA_MM2,
    RAMP_INTRA_MIN_DE,
    STENCIL_MIN_DOT_APERTURE_AREA_MM2,
    SevereDefect,
    SevereQualityDefectError,
    TYPOGRAPHY_MIN_COUNTER_AREA_MM2,
    TYPOGRAPHY_MIN_COUNTER_WIDTH_MM,
    VALID_SUB_STACK_BONDINGS,
    VirtualCutReport,
    WasmAuditFn,
    map_sub_stack_to_canonical_bonding,
    normalize_custom_palette,
    normalize_hex_color,
    normalize_palette_finishes,
)
from vendor.py.aesthetic_judge import format_aesthetic_restage_guidance as _format_aesthetic_restage_guidance
from vendor.py.audit_manufacturing_v7 import (
    AffineMat,
    IDENTITY_MAT,
    collect_svg_cut_and_pen_groups,
    parse_svg_len_pt,
    parse_svg_viewbox,
    sample_svg_path_rings,
)
from vendor.py.cardstock_qa_gate_v2 import evaluate_10point_qa_gate
from vendor.py.cardstock_swatches_v2 import CARDSTOCK_72
from vendor.py.exact_frame_fit import fit_image_to_interior
from vendor.py.hero_typography_audit import (
    audit_hero_object_guarantee,
    audit_typography_punctuation_integrity,
    count_svg_outer_and_hole_components,
    parse_svg_cut_layers_to_polygons,
    rasterize_svg_layers_mm,
)
from vendor.py.organic_silhouette_extractor import extract_organic_hero_mask_v2
from vendor.py.peel_integrity_hardener import audit_svg_peel_integrity
from vendor.py.perceptual_validation_gate import run_perceptual_validation_gate
from vendor.py.svg_design_space_validator import validate_svg_design_space_import
from vendor.py.virtual_cricut_vm import run_virtual_cricut as _run_virtual_cricut

_TEXT_STENCIL_LAYER_ID_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)

MAX_SOURCE_FG_DE = 32.0
MAX_SOURCE_FG_DE_LOW_BUDGET = 38.0
MAX_FOCAL_GAMUT_DE = 38.0
MAX_FOCAL_GAMUT_DE_LOW_BUDGET = 44.0
MAX_EDGE_GAMUT_DE = 48.0
MAX_EDGE_GAMUT_DE_LOW_BUDGET = 54.0
COMPACT_ORNAMENT_MAX_MM = 115.0
COMPACT_ORNAMENT_GAMUT_BONUS_DE = 6.0
COMPACT_SINGLE_PIECE_GAMUT_CEILING = 50.0
COMPACT_SINGLE_PIECE_FOCAL_CEILING = 54.0
COMPACT_SINGLE_PIECE_EDGE_CEILING = 60.0

# Single source of truth for CIELAB spatial-frequency uncraftability thresholds & user-facing diagnostics
HF_BLUR_SIGMA_MM = 0.65
HF_EDGE_DE_THRESH = 30.0
HF_UNCRAFTABLE_SELF_BLUR_DE = 18.0
HF_UNCRAFTABLE_MICRO_TV_DE = 10.0
HF_UNCRAFTABLE_EDGE_FRAC = 0.12
UNCRAFTABLE_HIGH_FREQ_MSG = (
    "Uploaded image contains extreme sub-millimeter noise or micro-patterns that cannot be cut cleanly "
    "on cardstock at this size. Please upload an illustration, silhouette, or photograph with clearer regions."
)

_CARDSTOCK_72_LAB: np.ndarray = cv2.cvtColor(
    np.array(
        [[[int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16)] for _, h in CARDSTOCK_72]],
        dtype=np.float32,
    )
    / 255.0,
    cv2.COLOR_RGB2Lab,
)[0]
_CARDSTOCK_72_NORM2: np.ndarray = np.sum(_CARDSTOCK_72_LAB * _CARDSTOCK_72_LAB, axis=1)


def count_layer_pieces(mask: Any) -> int:
    """Return connected-component piece count of a single binary layer mask."""
    if mask is None:
        return 0
    return int(cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), connectivity=8)[0] - 1)


def count_max_pieces(
    masks: List[Any],
    pinned_tail: int = 0,
    allowed_multipiece_indices: Optional[Any] = None,
) -> int:
    """Return max connected components across non-loose-letter structural layer masks."""
    if not masks:
        return 0
    end = len(masks) - 1 if (pinned_tail > 0 and len(masks) > 1) else len(masks)
    allowed_mp = {int(i) for i in (allowed_multipiece_indices or ())}
    counts = [
        int(cv2.connectedComponentsWithStats((masks[i] > 0).astype(np.uint8), connectivity=8)[0] - 1)
        for i in range(end)
        if i not in allowed_mp
    ]
    return max(counts, default=1)


def _check_pen_host_containment(
    masks: Optional[List[Any]],
    pen_draw_paths: Optional[List[Dict[str, Any]]],
    ppm: float,
) -> int:
    """Return count of pen vertices falling outside canvas bounds or outside their paired cut host mask."""
    if not pen_draw_paths:
        return 0
    if not masks:
        oob = 0
        for p in pen_draw_paths:
            pts = p.get("polylines_px") if p.get("polylines_px") is not None else (p.get("polylines_mm") or [])
            oob += sum(len(poly) for poly in pts)
        return oob

    H, W = masks[0].shape
    k3 = np.ones((3, 3), np.uint8)
    oob = 0
    for p in pen_draw_paths:
        h_idx = int(p.get("host_layer_idx", -1))
        polys_px = p.get("polylines_px")
        polys_mm = p.get("polylines_mm")
        if not (0 <= h_idx < len(masks)):
            pts = polys_px if polys_px is not None else (polys_mm or [])
            oob += sum(len(poly) for poly in pts)
            continue
        host_dil = cv2.dilate((masks[h_idx] > 0).astype(np.uint8), k3) > 0
        if polys_px is not None:
            for poly in polys_px:
                for x_px, y_px in poly:
                    ix = int(round(float(x_px)))
                    iy = int(round(float(y_px)))
                    if ix < 0 or ix >= W or iy < 0 or iy >= H or not host_dil[iy, ix]:
                        oob += 1
        elif polys_mm is not None:
            for poly in polys_mm:
                for x_mm, y_mm in poly:
                    ix = int(round(float(x_mm) * float(ppm)))
                    iy = int(round(float(y_mm) * float(ppm)))
                    if ix < 0 or ix >= W or iy < 0 or iy >= H or not host_dil[iy, ix]:
                        oob += 1
    return oob


_parse_svg_len_pt = parse_svg_len_pt


def _parse_svg_viewbox_from_root(root: ET.Element) -> Optional[Tuple[float, float, float, float]]:
    """Return (min_x, min_y, w_pt, h_pt) strictly from the XML root element's viewBox attribute."""
    return parse_svg_viewbox(root)


def _parse_svg_viewbox_pt(txt: str) -> Optional[Tuple[float, float, float, float]]:
    """Return (min_x, min_y, w_pt, h_pt) from the parsed XML root <svg> viewBox (ignoring comments/children)."""
    try:
        root = ET.fromstring(txt)
    except ET.ParseError:
        return None
    return _parse_svg_viewbox_from_root(root)


def _viewbox_pt_to_px(vb: Tuple[float, float, float, float], ppm: float) -> Tuple[int, int, float, float]:
    """Convert (min_x, min_y, w_pt, h_pt) into (W, H, sx, sy) at ppm."""
    _min_x, _min_y, w_pt, h_pt = vb
    w_mm = w_pt * MM_PER_PT
    h_mm = h_pt * MM_PER_PT
    W, H = max(8, int(round(w_mm * ppm))), max(8, int(round(h_mm * ppm)))
    return W, H, W / max(w_pt, 1e-6), H / max(h_pt, 1e-6)


def _parse_svg_viewbox_px(txt: str, ppm: float) -> Optional[Tuple[int, int, float, float]]:
    """Return (W, H, sx, sy) mapping SVG pt coordinates to raster pixels at ppm."""
    vb = _parse_svg_viewbox_pt(txt)
    if vb is None:
        return None
    return _viewbox_pt_to_px(vb, ppm)


def _parse_svg_path_geometry(
    d_str: str,
    sx: float,
    sy: float,
    sample_step_px: float = 2.0,
    mat: AffineMat = IDENTITY_MAT,
) -> Tuple[List[np.ndarray], List[Tuple[float, float]]]:
    """Parse all standard SVG path commands (with affine transform) into scaled rings and dense stroke sample points."""
    polys: List[np.ndarray] = []
    pts_out: List[Tuple[float, float]] = []
    step = max(0.1, float(sample_step_px))
    for raw_pts, closed in sample_svg_path_rings(d_str or "", mat=mat, cubic_steps=8, quad_steps=6):
        if not raw_pts:
            continue
        scaled = [(x * sx, y * sy) for x, y in raw_pts]
        if len(scaled) >= 3:
            polys.append(np.array(scaled, dtype=np.float64))
        pts_out.append(scaled[0])
        seg_pairs = list(zip(scaled[:-1], scaled[1:]))
        if closed and len(scaled) >= 2:
            seg_pairs.append((scaled[-1], scaled[0]))
        for (x0, y0), (x1, y1) in seg_pairs:
            dist = math.hypot(x1 - x0, y1 - y0)
            n = max(1, min(64, int(math.ceil(dist / step))))
            for k in range(1, n + 1):
                t = k / float(n)
                pts_out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    return polys, pts_out


def _rasterize_svg_cut_paths(
    paths: List[Any],
    H: int,
    W: int,
    sx: float,
    sy: float,
) -> np.ndarray:
    """Rasterize SVG cut <path> elements (with cumulative affine transforms) using physical even-odd cut parity."""
    mask = np.zeros((H, W), dtype=np.uint8)
    for item in paths:
        if isinstance(item, tuple):
            p, p_mat = item
        else:
            p, p_mat = item, IDENTITY_MAT
        polys_f, _ = _parse_svg_path_geometry(p.attrib.get("d", ""), sx, sy, mat=p_mat)
        polys = [np.rint(poly).astype(np.int32) for poly in polys_f]
        # Drag blade physically severs every closed contour regardless of fill-rule="nonzero" vs "evenodd"
        pmask = np.zeros((H, W), dtype=np.uint8)
        for poly in polys:
            tmp = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(tmp, [poly], 1)
            pmask ^= tmp
        mask |= pmask
    return mask > 0


def _collect_svg_structure(
    root: ET.Element,
    base_mat: AffineMat = IDENTITY_MAT,
) -> Tuple[
    List[Tuple[str, List[Tuple[ET.Element, AffineMat]]]],
    List[Tuple[str, str, List[Tuple[ET.Element, AffineMat]]]],
    List[Tuple[str, List[Tuple[ET.Element, AffineMat]], Optional[ET.Element]]],
    List[Tuple[str, str, List[Tuple[ET.Element, AffineMat]], Optional[ET.Element]]],
    List[str],
]:
    """Delegate SVG cut/pen DOM traversal to canonical vendor.py.audit_manufacturing_v7.collect_svg_cut_and_pen_groups."""
    svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=base_mat)
    return (
        svg_struct["cut_groups"],
        svg_struct["pen_groups"],
        svg_struct["cut_entries"],
        svg_struct["pen_entries"],
        svg_struct["duplicate_ids"],
    )


def _collect_svg_cut_and_pen_groups(
    root: ET.Element,
    base_mat: AffineMat = IDENTITY_MAT,
) -> Tuple[List[Tuple[str, List[Tuple[ET.Element, AffineMat]]]], List[Tuple[str, str, List[Tuple[ET.Element, AffineMat]]]]]:
    """Collect cut and pen draw groups with cumulative affine transforms while skipping <defs>/<clipPath>/<mask>."""
    cut_groups, pen_groups, _cut_entries, _pen_entries, _dup_ids = _collect_svg_structure(root, base_mat=base_mat)
    return cut_groups, pen_groups


def _build_host_cut_geom_mm(paths: List[Any]):
    """Build exact world-mm Shapely exterior-minus-holes geometry for a host *_Cut group."""
    from shapely.geometry import Polygon as _ShPoly
    from shapely.ops import unary_union

    path_geoms = []
    for item in paths:
        if isinstance(item, tuple):
            p, p_mat = item
        else:
            p, p_mat = item, IDENTITY_MAT
        fill_rule = p.attrib.get("fill-rule", "nonzero").strip().lower()
        polys_mm, _ = _parse_svg_path_geometry(p.attrib.get("d", ""), MM_PER_PT, MM_PER_PT, mat=p_mat)
        rings = []
        for poly in polys_mm:
            s_area = 0.5 * float(np.sum(poly[:, 0] * np.roll(poly[:, 1], -1) - np.roll(poly[:, 0], -1) * poly[:, 1]))
            if abs(s_area) < 1e-6:
                continue
            try:
                sp = _ShPoly(poly)
                if not sp.is_valid:
                    sp = sp.buffer(0)
                if not sp.is_empty:
                    rings.append((s_area, sp))
            except Exception:
                continue
        if not rings:
            continue
        # Physical drag-blade cut parity: Cricut physically cuts EVERY closed subpath contour regardless of
        # fill-rule="nonzero", so same-winding nested loops still sever open holes via XOR / symmetric_difference.
        pgeom = _ShPoly()
        for _, sp in rings:
            pgeom = pgeom.symmetric_difference(sp)
        if not pgeom.is_valid:
            pgeom = pgeom.buffer(0)
        if not pgeom.is_empty:
            path_geoms.append(pgeom)
    return unary_union(path_geoms) if path_geoms else _ShPoly()


def _check_svg_pen_host_containment(svg_path: Path, ppm: float = 5.0) -> int:
    """Verify compiled SVG pen draw strokes stay continuously inside paired *_Cut geometry via Shapely LineString."""
    from shapely.geometry import LineString as _ShLineString, Point as _ShPoint, box as _sh_box
    from shapely.prepared import prep as _sh_prep

    if not svg_path.is_file():
        return 0
    txt = svg_path.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(txt)
    except ET.ParseError:
        return 0
    vb = _parse_svg_viewbox_from_root(root)
    if vb is None:
        return 0
    min_x, min_y, w_pt, h_pt = vb
    w_mm, h_mm = w_pt * MM_PER_PT, h_pt * MM_PER_PT
    vb_mat: AffineMat = (1.0, 0.0, 0.0, 1.0, -min_x, -min_y)
    svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=vb_mat)
    cut_entries = svg_struct["cut_entries"]
    pen_entries = svg_struct["pen_entries"]
    dup_ids = svg_struct["duplicate_ids"]
    hidden_pen_count = int(svg_struct.get("hidden_pen_count", 0))
    if not pen_entries:
        return hidden_pen_count

    sibling_cuts: Dict[Tuple[int, str], List[List[Tuple[ET.Element, AffineMat]]]] = {}
    global_cuts: Dict[str, List[List[Tuple[ET.Element, AffineMat]]]] = {}
    for cut_gid, c_paths, enc_pg in cut_entries:
        global_cuts.setdefault(cut_gid, []).append(c_paths)
        if enc_pg is not None:
            sibling_cuts.setdefault((id(enc_pg), cut_gid), []).append(c_paths)

    dup_id_set = set(dup_ids)
    host_cache: Dict[Any, Any] = {}
    tol_mm = 0.25
    sheet_box = _sh_box(-tol_mm, -tol_mm, w_mm + tol_mm, h_mm + tol_mm)
    oob = hidden_pen_count
    for pen_gid, host_id, p_paths, enc_pg in pen_entries:
        pen_geoms: List[Any] = []
        for p, p_mat in p_paths:
            for raw_pts, closed in sample_svg_path_rings(
                p.attrib.get("d", ""),
                mat=p_mat,
                cubic_steps=16,
                quad_steps=12,
                arc_steps_per_90deg=16,
            ):
                if not raw_pts:
                    continue
                pts_mm = [(x * MM_PER_PT, y * MM_PER_PT) for x, y in raw_pts]
                if closed and len(pts_mm) >= 2 and pts_mm[0] != pts_mm[-1]:
                    pts_mm.append(pts_mm[0])
                if len(pts_mm) == 1:
                    pen_geoms.append(_ShPoint(pts_mm[0]))
                else:
                    pen_geoms.append(_ShLineString(pts_mm))
        if not pen_geoms:
            # Empty pen draw group carries zero draw geometry -> fail containment
            oob += 1
            continue
        if not host_id:
            oob += len(pen_geoms)
            continue

        # Resolve host *_Cut strictly within enclosing *_PenGroup siblings first, then unique global ID
        resolved_paths: Optional[List[Tuple[ET.Element, AffineMat]]] = None
        cache_key: Any = None
        if enc_pg is not None:
            sib_list = sibling_cuts.get((id(enc_pg), host_id), [])
            if len(sib_list) == 1:
                resolved_paths = sib_list[0]
                cache_key = ("pg", id(enc_pg), host_id)
            elif len(sib_list) > 1:
                oob += len(pen_geoms)
                continue
        if resolved_paths is None:
            glob_list = global_cuts.get(host_id, [])
            if len(glob_list) == 1:
                resolved_paths = glob_list[0]
                cache_key = ("global", host_id)
        if resolved_paths is None:
            oob += len(pen_geoms)
            continue

        if cache_key not in host_cache:
            raw_geom = _build_host_cut_geom_mm(resolved_paths)
            if raw_geom.is_empty:
                host_cache[cache_key] = None
            else:
                allowed = raw_geom.buffer(tol_mm).intersection(sheet_box)
                host_cache[cache_key] = None if allowed.is_empty else _sh_prep(allowed)
        host_prep = host_cache[cache_key]
        if host_prep is None:
            oob += len(pen_geoms)
            continue
        for geom in pen_geoms:
            if host_prep.covers(geom):
                continue
            if geom.geom_type == "LineString":
                coords = list(geom.coords)
                bad_segs = sum(
                    1
                    for a, b in zip(coords[:-1], coords[1:])
                    if not host_prep.covers(_ShLineString([a, b]))
                )
                oob += max(1, bad_segs)
            else:
                oob += 1
        if host_id in dup_id_set or pen_gid in dup_id_set:
            oob += max(1, len(pen_geoms))
    return oob


def _extract_svg_interior_holes_mm(paths: List[Any]) -> Tuple[Optional[Tuple[float, float, float, float]], List[Tuple[float, float, float, float]]]:
    """Return (bbox_mm, [(area_mm2, circularity, cx_mm, cy_mm), ...]) for interior holes of a cut layer."""
    from shapely.geometry import Polygon as _ShPoly

    geom = _build_host_cut_geom_mm(paths)
    if geom.is_empty:
        return None, []
    geoms = (
        [geom]
        if geom.geom_type == "Polygon"
        else [g for g in getattr(geom, "geoms", ()) if g.geom_type == "Polygon"]
    )
    holes: List[Tuple[float, float, float, float]] = []
    for poly in geoms:
        for ring in poly.interiors:
            hp = _ShPoly(ring)
            area = float(hp.area)
            perim = float(hp.length)
            if area <= 1e-4 or perim <= 1e-4:
                continue
            circ = (4.0 * math.pi * area) / (perim * perim)
            c = hp.centroid
            holes.append((area, circ, float(c.x), float(c.y)))
    return geom.bounds, holes


def _extract_svg_hole_details_mm(
    paths: List[Any],
) -> Tuple[Any, List[Tuple[Any, float, float, float, float, float]]]:
    """Return (geom_mm, [(hole_poly, area_mm2, circularity, cx_mm, cy_mm, min_rim_mm), ...]) for a cut layer."""
    from shapely.geometry import Polygon as _ShPoly

    geom = _build_host_cut_geom_mm(paths)
    if geom.is_empty:
        return geom, []
    geoms = (
        [geom]
        if geom.geom_type == "Polygon"
        else [g for g in getattr(geom, "geoms", ()) if g.geom_type == "Polygon"]
    )
    details: List[Tuple[Any, float, float, float, float, float]] = []
    for poly in geoms:
        ext_ring = poly.exterior
        interiors = list(poly.interiors)
        for idx_r, ring in enumerate(interiors):
            hp = _ShPoly(ring)
            if not hp.is_valid:
                hp = hp.buffer(0)
            if hp.is_empty:
                continue
            if hp.geom_type != "Polygon":
                hp_parts = [g for g in getattr(hp, "geoms", ()) if g.geom_type == "Polygon" and not g.is_empty]
                if not hp_parts:
                    continue
                hp = max(hp_parts, key=lambda g: g.area)
            area = float(hp.area)
            perim = float(hp.length)
            if area <= 1e-4 or perim <= 1e-4:
                continue
            circ = (4.0 * math.pi * area) / (perim * perim)
            c = hp.centroid
            rim_mm = float(hp.exterior.distance(ext_ring))
            for j_r, other_ring in enumerate(interiors):
                if j_r != idx_r:
                    rim_mm = min(rim_mm, float(hp.exterior.distance(other_ring)))
            details.append((hp, area, circ, float(c.x), float(c.y), rim_mm))
    return geom, details


def _check_svg_ornament_eyelet(cut_groups: List[Tuple[str, List[Tuple[ET.Element, AffineMat]]]]) -> bool:
    """Certify diecut_ornament L00 carries an intact, cuttable, circular eyelet bore + solid rim unobstructed by L01+."""
    from shapely.ops import unary_union

    if not cut_groups:
        return False
    geom0, details0 = _extract_svg_hole_details_mm(cut_groups[0][1])
    if geom0.is_empty or not details0:
        return False
    _minx0, miny0, _maxx0, maxy0 = geom0.bounds
    h0 = max(1.0, float(maxy0 - miny0))
    top_limit_y = float(miny0) + max(18.0, 0.35 * h0)

    min_rim_mm = 0.95
    min_bore_r_mm = 0.70  # >= 1.4 mm inscribed bore diameter (standard 3.2 mm bore has r=1.6 mm)
    cand0 = [
        (hp, area, circ, cx, cy, rim)
        for hp, area, circ, cx, cy, rim in details0
        if 3.0 <= area <= 60.0
        and circ >= 0.55
        and cy <= top_limit_y
        and rim >= min_rim_mm
        and not hp.buffer(-min_bore_r_mm).is_empty
    ]
    if not cand0:
        return False
    if len(cut_groups) < 2:
        return True

    # Verify L01+ does not plug L00's open hanging bore; if L01 carries an overlapping/legacy bore, verify its rim is peel-safe.
    geom1, details1 = _extract_svg_hole_details_mm(cut_groups[1][1])
    upper_geoms = [geom1] if not geom1.is_empty else []
    for _gid, paths_u in cut_groups[2:]:
        gu = _build_host_cut_geom_mm(paths_u)
        if not gu.is_empty:
            upper_geoms.append(gu)
    upper_union = unary_union(upper_geoms) if upper_geoms else None

    for hp0, area0, _circ0, _cx0, _cy0, _rim0 in cand0:
        if upper_union is not None and not upper_union.is_empty and upper_union.intersects(hp0):
            open_bore = hp0.difference(upper_union)
            if open_bore.is_empty:
                continue
            if float(open_bore.area) < max(3.0, 0.70 * area0):
                continue
            if open_bore.buffer(-0.65).is_empty:
                continue

        l1_overlapping = [
            (hp1, a1, c1, rim1)
            for hp1, a1, c1, _cx1, _cy1, rim1 in details1
            if hp1.intersects(hp0) or hp1.contains(hp0.centroid)
        ]
        if l1_overlapping:
            l1_safe = any(
                a1 >= 3.0 and c1 >= 0.55 and rim1 >= min_rim_mm and not hp1.buffer(-0.65).is_empty
                for hp1, a1, c1, rim1 in l1_overlapping
            )
            if not l1_safe:
                continue
        return True
    return False


def _check_svg_frame_rim_intact(
    svg_masks: List[np.ndarray],
    frame_tail: int,
    pinned_tail: int,
    ppm: float,
    min_edge_cov: float = 0.60,
) -> bool:
    """Verify every trailing MatFrame/bevel layer retains >=min_edge_cov coverage along all 4 outer perimeter rails."""
    del pinned_tail  # Pinned shadowbox banner layers sit beneath trailing MatFrame bezels, not above them.
    if frame_tail <= 0 or not svg_masks:
        return True
    end = len(svg_masks)
    start = max(0, end - int(frame_tail))
    if start >= end:
        return False
    H, W = svg_masks[0].shape
    band = max(2, int(round(1.5 * float(ppm))))
    if H <= 2 * band + 2 or W <= 2 * band + 2:
        return True
    for m in svg_masks[start:end]:
        top_c = float(m[1:1 + band, :].any(axis=0).mean())
        bot_c = float(m[H - 1 - band:H - 1, :].any(axis=0).mean())
        left_c = float(m[:, 1:1 + band].any(axis=1).mean())
        right_c = float(m[:, W - 1 - band:W - 1].any(axis=1).mean())
        if min(top_c, bot_c, left_c, right_c) < float(min_edge_cov):
            return False
    return True


def _filter_kwargs(fn: Any, candidates: Dict[str, Any]) -> Dict[str, Any]:
    """Filter optional keyword arguments against target function signature."""
    params = inspect.signature(fn).parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return dict(candidates)
    return {k: v for k, v in candidates.items() if k in params}


def _is_amodal_exempt_layer(entry: Any) -> bool:
    """Return True when layer metadata marks an amodal_completed base or occluded_subpart."""
    if entry is None:
        return False
    if isinstance(entry, dict):
        ac = entry.get("amodal_completed")
        sm = str(entry.get("support_mode") or "").strip().lower()
    else:
        ac = getattr(entry, "amodal_completed", None)
        sm = str(getattr(entry, "support_mode", "") or "").strip().lower()
    ac_true = (ac is True) or (not isinstance(ac, str) and bool(ac))
    return ac_true or sm in ("amodal_base", "occluded_subpart")


def _count_duplicate_adjacent_layers(
    masks: Optional[List[Any]],
    layer_metadata: Optional[Sequence[Any]] = None,
) -> int:
    """Count consecutive identical cut-layer masks (prevents wasted duplicate mats; exempts amodal assemblies)."""
    if not masks or len(masks) < 2:
        return 0
    dups = 0
    for i in range(1, len(masks)):
        a = masks[i - 1] > 0
        b = masks[i] > 0
        if a.shape == b.shape and not np.any(a ^ b):
            if layer_metadata is not None:
                prev_exempt = (i - 1) < len(layer_metadata) and _is_amodal_exempt_layer(layer_metadata[i - 1])
                cur_exempt = i < len(layer_metadata) and _is_amodal_exempt_layer(layer_metadata[i])
                if prev_exempt or cur_exempt:
                    continue
            dups += 1
    return dups


def _inspect_svg_layers_at_ppm(
    svg_path: Path,
    ppm: float = 4.0,
) -> Tuple[List[Tuple[str, List[Tuple[ET.Element, AffineMat]]]], List[np.ndarray], List[str]]:
    """Parse XML root viewBox once and return (cut_groups, rasterized_masks_at_ppm, duplicate_layer_ids)."""
    if not svg_path.is_file():
        return [], [], []
    txt = svg_path.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(txt)
    except ET.ParseError:
        return [], [], []
    vb_pt = _parse_svg_viewbox_from_root(root)
    if vb_pt is None:
        return [], [], []
    min_x, min_y, _w_pt, _h_pt = vb_pt
    W, H, sx, sy = _viewbox_pt_to_px(vb_pt, ppm=ppm)
    vb_mat: AffineMat = (1.0, 0.0, 0.0, 1.0, -min_x, -min_y)
    cut_groups, _pen_groups, _cut_e, _pen_e, dup_ids = _collect_svg_structure(root, base_mat=vb_mat)
    if not cut_groups:
        return [], [], dup_ids
    svg_masks = [_rasterize_svg_cut_paths(paths, H, W, sx, sy) for _, paths in cut_groups]
    return cut_groups, svg_masks, dup_ids


def _rasterize_svg_layers_at_ppm(
    svg_path: Path,
    ppm: float = 4.0,
) -> Tuple[List[Tuple[str, List[Tuple[ET.Element, AffineMat]]]], List[np.ndarray]]:
    """Parse XML root viewBox once and return (cut_groups, rasterized_masks_at_ppm)."""
    cut_groups, svg_masks, _dup_ids = _inspect_svg_layers_at_ppm(svg_path, ppm=ppm)
    return cut_groups, svg_masks


def rasterize_svg_layers_at_ppm(svg_path: Path, ppm: float = 10.0) -> List[np.ndarray]:
    """Rasterize compiled SVG cut groups into boolean layer masks at ppm."""
    _cut_groups, svg_masks = _rasterize_svg_layers_at_ppm(Path(svg_path), ppm=float(ppm))
    return svg_masks


def inspect_svg_cubic_degradation(
    svg_path: Path,
    *,
    min_line_segs: int = 60,
    min_ratio: float = 0.35,
) -> List[int]:
    """Return sorted 0-based cut-group indices that fell back to dense polylines (L >= min_line_segs and C/(C+L) < min_ratio)."""
    p = Path(svg_path)
    if not p.is_file():
        return []
    try:
        root = ET.fromstring(p.read_text(encoding="utf-8"))
    except ET.ParseError:
        return []
    cut_groups, _pen_groups = _collect_svg_cut_and_pen_groups(root)
    degraded: List[int] = []
    for idx, (_gid, shapes) in enumerate(cut_groups):
        c_cnt = 0
        l_cnt = 0
        for el, _mat in shapes:
            d_str = el.attrib.get("d", "")
            if d_str:
                c_cnt += d_str.count("C") + d_str.count("c")
                l_cnt += d_str.count("L") + d_str.count("l")
        if l_cnt >= int(min_line_segs) and (float(c_cnt) / float(max(1, c_cnt + l_cnt))) < float(min_ratio):
            degraded.append(idx)
    return degraded


def _count_svg_duplicate_layers(
    svg_path: Path,
    ppm: float = 4.0,
    layer_metadata: Optional[Sequence[Any]] = None,
) -> int:
    """Rasterize compiled SVG cut groups (with transforms) at ppm and count consecutive bit-identical cut layers."""
    _cut_groups, svg_masks = _rasterize_svg_layers_at_ppm(svg_path, ppm=ppm)
    if len(svg_masks) < 2:
        return 0
    return _count_duplicate_adjacent_layers(svg_masks, layer_metadata=layer_metadata)


def _parse_hex_rgb(hex_str: str) -> Tuple[int, int, int]:
    h = str(hex_str).strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return (255, 255, 255)
    try:
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))
    except ValueError:
        return (255, 255, 255)


_SVG_STYLE_FILL_RE = re.compile(r"(?:^|;)\s*fill\s*:\s*([^;]+)", re.IGNORECASE)


def _extract_el_fill_value(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    raw = str(el.attrib.get("fill") or "").strip()
    if not raw:
        st = str(el.attrib.get("style") or "")
        if st:
            m = _SVG_STYLE_FILL_RE.search(st)
            if m:
                raw = m.group(1).strip()
    return raw


def _extract_svg_cut_layer_fills(svg_path: Path) -> List[Tuple[int, str, List[str]]]:
    """Return [(layer_idx, group_id, [normalized_fill_hex, ...])] for every compiled SVG cut group."""
    if not svg_path.is_file():
        return []
    try:
        root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    except ET.ParseError:
        return []
    _cut_groups, _pen_groups, cut_entries, _pen_entries, _dup_ids = _collect_svg_structure(root)
    out: List[Tuple[int, str, List[str]]] = []
    for idx, (gid, paths, grp_el) in enumerate(cut_entries):
        grp_fill = _extract_el_fill_value(grp_el)
        fills: List[str] = []
        seen: set[str] = set()
        for el, _mat in paths:
            raw = _extract_el_fill_value(el) or grp_fill
            if not raw:
                continue
            low = raw.strip().lower()
            if low in ("none", "transparent", "currentcolor"):
                continue
            try:
                norm_hx = normalize_hex_color(raw)
            except ValueError:
                norm_hx = raw.strip().upper()
            if norm_hx not in seen:
                seen.add(norm_hx)
                fills.append(norm_hx)
        if not fills and grp_fill and grp_fill.strip().lower() not in ("none", "transparent", "currentcolor"):
            try:
                fills.append(normalize_hex_color(grp_fill))
            except ValueError:
                fills.append(grp_fill.strip().upper())
        out.append((idx, str(gid), fills))
    return out


def _eval_lab_gamut_metrics(
    lab_ref_img: np.ndarray,
    lab_c_img: np.ndarray,
    fg: np.ndarray,
) -> Tuple[float, float, float, float, float]:
    """Return (raw_dE, gamut_dE, focal_gamut_dE, edge_gamut_dE, edge_retention) against CARDSTOCK_72."""
    lab_s = lab_ref_img[fg]
    lab_c = lab_c_img[fg]
    n_fg = len(lab_s)
    raw_sum = 0.0
    gde = np.empty(n_fg, dtype=np.float32)
    chunk = 32768
    for i in range(0, n_fg, chunk):
        ls = lab_s[i:i + chunk]
        lc = lab_c[i:i + chunk]
        raw_sum += float(np.sqrt(np.sum((ls - lc) ** 2, axis=1)).sum())
        d2 = np.sum(ls * ls, axis=1, keepdims=True) + _CARDSTOCK_72_NORM2[None, :] - 2.0 * (ls @ _CARDSTOCK_72_LAB.T)
        proj = _CARDSTOCK_72_LAB[np.argmin(d2, axis=1)]
        gde[i:i + chunk] = np.sqrt(np.sum((proj - lc) ** 2, axis=1))
    gamut_mean = float(gde.mean())
    sig = max(1.0, min(fg.shape) * 0.015)
    # Normalized masked blur prevents out-of-fg dark backgrounds from bleeding false saliency onto silhouette rims
    fg_f = fg.astype(np.float32)
    wt_bl = cv2.GaussianBlur(fg_f, (0, 0), sigmaX=sig)
    lab_bl = cv2.GaussianBlur(lab_ref_img * fg_f[:, :, None], (0, 0), sigmaX=sig) / np.maximum(
        wt_bl[:, :, None], 1e-4
    )
    mean_lab = lab_s.mean(axis=0)
    sal = np.sqrt(np.sum((lab_bl[fg] - mean_lab) ** 2, axis=1))
    if n_fg >= 20 and float(sal.max() - sal.min()) > 1.0:
        w = sal * sal
        focal_mean = float((gde * w).sum() / max(float(w.sum()), 1e-6))
    else:
        focal_mean = gamut_mean
    em_s = np.hypot(
        cv2.Sobel(lab_ref_img[:, :, 0], cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(lab_ref_img[:, :, 0], cv2.CV_32F, 0, 1, ksize=3),
    )
    em_c = np.hypot(
        cv2.Sobel(lab_c_img[:, :, 0], cv2.CV_32F, 1, 0, ksize=3),
        cv2.Sobel(lab_c_img[:, :, 0], cv2.CV_32F, 0, 1, ksize=3),
    )
    # Restrict Sobel edge weights to interior foreground pixels (>= 2 px inside fg) so background-to-foreground
    # silhouette steps and halo rims never pollute edge_gamut_dE, and allow ±2 px (~0.4 mm) local cuttable
    # registration tolerance on cardstock seams (masked strictly to valid fg pixels).
    fg_u8 = fg.astype(np.uint8)
    fg_int = cv2.erode(fg_u8, np.ones((7, 7), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    if int(fg_int.sum()) < 20:
        fg_int = cv2.erode(fg_u8, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    edge_mask = fg_int if int(fg_int.sum()) >= 20 else fg
    pad_val = float(gde.max()) + 1.0 if n_fg > 0 else 1e6
    gde_img = np.full(fg.shape, pad_val, dtype=np.float32)
    gde_img[fg] = gde
    gde_reg = cv2.erode(
        gde_img,
        np.ones((5, 5), np.uint8),
        borderType=cv2.BORDER_CONSTANT,
        borderValue=pad_val,
    )
    ew = em_s[edge_mask]
    gde_e = gde_reg[edge_mask]
    ew_sum = float(ew.sum())
    if len(gde_e) >= 20 and ew_sum > 1e-3 and int((ew >= 10.0).sum()) >= 20:
        edge_de = float((gde_e * ew).sum() / ew_sum)
        thr_e = max(float(np.percentile(ew, 75)), 15.0)
        strong_s = (em_s >= thr_e) & edge_mask
        n_strong = int(strong_s.sum())
        if n_strong > 0:
            has_c_edge = cv2.dilate((em_c >= 12.0).astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
            edge_ret = float((strong_s & has_c_edge).sum()) / float(n_strong)
        else:
            edge_ret = 1.0
    else:
        edge_de = gamut_mean
        edge_ret = 1.0
    return (
        round(raw_sum / n_fg, 2),
        round(gamut_mean, 2),
        round(focal_mean, 2),
        round(edge_de, 2),
        round(edge_ret, 3),
    )


def _extract_diecut_source_hero(
    src_u8: np.ndarray,
    edge_px: np.ndarray,
    target_max_mm: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract and tight-crop die-cut source hero RGB and mask using canonical frame-stripping and speck rejection."""
    try:
        src_hero, _, _, _ = extract_organic_hero_mask_v2(src_u8, target_max_mm=target_max_mm)
    except ValueError:
        bg_col = np.median(edge_px, axis=0).astype(np.float32)
        src_hero = np.linalg.norm(src_u8.astype(np.float32) - bg_col, axis=2) > 18.0
    if src_hero.any():
        ys_s, xs_s = np.where(src_hero)
        y0, y1 = int(ys_s.min()), int(ys_s.max()) + 1
        x0, x1 = int(xs_s.min()), int(xs_s.max()) + 1
        return src_u8[y0:y1, x0:x1], src_hero[y0:y1, x0:x1]
    return src_u8, np.ones(src_u8.shape[:2], dtype=bool)


def _is_diecut_halo_layer(
    outer_m: np.ndarray,
    inner_u: np.ndarray,
    banner_dil: Optional[np.ndarray],
    eff_ppm: float,
) -> Tuple[bool, Optional[np.ndarray], float, float]:
    """Return (is_halo, edt_outer_mm, r_halo_med_mm, r_halo_hi_mm) testing whether outer_m wraps inner_u as a die-cut halo rim."""
    a_out = int(outer_m.sum())
    a_in = int(inner_u.sum())
    if a_out <= 0 or a_in <= 0:
        return False, None, 0.0, 0.0
    if int((inner_u & outer_m).sum()) < int(0.90 * a_in):
        return False, None, 0.0, 0.0
    outer_clean = (outer_m & (~banner_dil)) if banner_dil is not None else outer_m
    if not outer_clean.any():
        return False, None, 0.0, 0.0
    outer_pad = np.pad(outer_clean.astype(np.uint8), 1, mode="constant", constant_values=0)
    edt_outer_mm = cv2.distanceTransform(outer_pad, cv2.DIST_L2, 5)[1:-1, 1:-1] / eff_ppm
    filled_in = binary_fill_holes(inner_u)
    ext_edge = filled_in & (
        ~(cv2.erode(filled_in.astype(np.uint8), np.ones((3, 3), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0)
    )
    if banner_dil is not None and (ext_edge & (~banner_dil)).any():
        ext_edge = ext_edge & (~banner_dil)
    d_edge = edt_outer_mm[ext_edge]
    if d_edge.size == 0:
        return False, None, 0.0, 0.0
    # A genuine die-cut halo surrounds >=70% of inner_u's exterior silhouette with a >=0.65mm margin
    # (rejecting flush artwork layers sharing outer silhouette edges and huge concentric non-halo bases).
    frac_inset = float((d_edge >= 0.65).mean())
    med_mm = float(np.median(d_edge))
    p25_mm = float(np.percentile(d_edge, 25))
    if frac_inset < 0.70 or med_mm < 0.85 or p25_mm > 6.5:
        return False, None, 0.0, 0.0
    rim_samples = d_edge[d_edge <= 6.5]
    r_halo_med_mm = max(2.2, float(np.median(rim_samples))) if rim_samples.size > 0 else 2.5
    r_halo_hi_mm = max(3.2, min(6.0, float(np.percentile(rim_samples, 95)) + 0.5)) if rim_samples.size > 0 else 3.5
    return True, edt_outer_mm, r_halo_med_mm, r_halo_hi_mm


def _bbox_aspect_err(mask: np.ndarray, target_aspect: float) -> float:
    """Return |log(mask_aspect / target_aspect)| for a non-empty boolean mask."""
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return float("inf")
    bw = int(xs.max()) - int(xs.min()) + 1
    bh = int(ys.max()) - int(ys.min()) + 1
    asp = float(bw) / float(max(1, bh))
    return abs(math.log(max(asp, 1e-6) / max(float(target_aspect), 1e-6)))


def _prune_stray_trim_slivers(cand: np.ndarray, anchor_mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Drop tiny disconnected trim slivers outside anchor_mask so a 1-2px leftover rim never stretches the bbox."""
    if not cand.any():
        return cand
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8), connectivity=8)
    if n_cc <= 2:
        return cand
    areas = st[1:, cv2.CC_STAT_AREA]
    max_area = int(areas.max())
    min_keep = max(1, int(round(0.15 * max_area)))
    out = np.zeros_like(cand, dtype=bool)
    for lbl in range(1, n_cc):
        cm = cc == lbl
        if int(st[lbl, cv2.CC_STAT_AREA]) >= min_keep or (anchor_mask is not None and bool((cm & anchor_mask).any())):
            out |= cm
    return out if out.any() else cand


def _find_top_ornament_eyelet_hole(base_m: np.ndarray, eff_ppm: float) -> Optional[Tuple[float, float]]:
    """Return (cx_px, cy_px) of an open circular hanging eyelet hole in the upper ornament zone, or None."""
    ys_b, _ = np.where(base_m)
    if len(ys_b) == 0:
        return None
    y0_b = int(ys_b.min())
    bh_b = max(1, int(ys_b.max()) - y0_b + 1)
    top_limit_y = float(y0_b) + max(18.0 * eff_ppm, 0.35 * float(bh_b))
    holes_m = binary_fill_holes(base_m) & (~base_m)
    if not holes_m.any():
        return None
    n_cc, cc, st, cen = cv2.connectedComponentsWithStats(holes_m.astype(np.uint8), connectivity=8)
    p2 = eff_ppm * eff_ppm
    best: Optional[Tuple[float, float, float]] = None
    for lbl in range(1, n_cc):
        area_mm2 = float(st[lbl, cv2.CC_STAT_AREA]) / max(p2, 1e-6)
        if not (3.0 <= area_mm2 <= 60.0):
            continue
        cx, cy = float(cen[lbl, 0]), float(cen[lbl, 1])
        if cy > top_limit_y:
            continue
        cnts, _ = cv2.findContours((cc == lbl).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            continue
        perim = float(cv2.arcLength(cnts[0], True))
        if perim <= 1e-3:
            continue
        circ = (4.0 * math.pi * float(st[lbl, cv2.CC_STAT_AREA])) / (perim * perim)
        if circ < 0.55:
            continue
        if best is None or cy < best[0]:
            best = (cy, cx, cy)
    return (best[1], best[2]) if best is not None else None


def _resolve_diecut_artwork_mask(
    masks: List[Any],
    end_idx: int,
    n_use: int,
    pinned_tail: int,
    ppm: float,
    mode: str = "",
    src_aspect: Optional[float] = None,
) -> Tuple[np.ndarray, int]:
    """Detect the true count of outer die-cut halos (0, 1, or 2), recover major dropped hero chunks, and exclude synthetic banner/eyelet protrusions."""
    base_m = masks[0] > 0
    if end_idx < 2:
        return base_m, 0
    eff_ppm = float(ppm) if float(ppm) > 0 else 5.0
    banner_u: Optional[np.ndarray] = None
    banner_dil: Optional[np.ndarray] = None
    if pinned_tail > 0 and end_idx < n_use:
        banner_u = np.zeros_like(base_m)
        for m in masks[end_idx:n_use]:
            banner_u |= (m > 0)
        if banner_u.any():
            r_ban = max(1, int(round(5.0 * eff_ppm)))
            k_ban = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_ban + 1, 2 * r_ban + 1))
            banner_dil = cv2.dilate(banner_u.astype(np.uint8), k_ban) > 0
        else:
            banner_u = None

    art_from_1 = np.zeros_like(base_m)
    for m in masks[1:end_idx]:
        art_from_1 |= (m > 0)
    if not art_from_1.any():
        return base_m, 0

    is_h0, edt_h0, r0_med, r0_hi = _is_diecut_halo_layer(base_m, art_from_1, banner_dil, eff_ppm)
    if not is_h0:
        art_out: np.ndarray = base_m
        n_halos = 0
    else:
        n_halos = 1
        art_inner = art_from_1
        edt_halo_mm = edt_h0
        r_halo_med_mm = r0_med
        r_halo_hi_mm = r0_hi

        if end_idx >= 3:
            m1 = masks[1] > 0
            a1 = int(m1.sum())
            art_from_2 = np.zeros_like(base_m)
            for m in masks[2:end_idx]:
                art_from_2 |= (m > 0)
            if a1 > 0 and art_from_2.any() and int((m1 & base_m).sum()) >= int(0.95 * a1):
                is_h0_over_1, _, _, _ = _is_diecut_halo_layer(base_m, m1, banner_dil, eff_ppm)
                is_h1_over_2, edt_h1, r1_med, r1_hi = _is_diecut_halo_layer(m1, art_from_2, banner_dil, eff_ppm)
                if is_h0_over_1 and is_h1_over_2:
                    n_halos = 2
                    art_inner = art_from_2
                    edt_halo_mm = edt_h1
                    r_halo_med_mm = r1_med
                    r_halo_hi_mm = r1_hi

        aa = int(art_inner.sum())
        if edt_halo_mm is None or aa <= 0:
            art_out = art_inner
        else:
            l_extra = (edt_halo_mm >= r_halo_hi_mm) & (~art_inner)
            keep_extra = np.zeros_like(base_m)
            if l_extra.any():
                min_chunk_px = max(int(0.04 * aa), int(round(60.0 * eff_ppm * eff_ppm)))
                n_cc, cc, st, _ = cv2.connectedComponentsWithStats(l_extra.astype(np.uint8), connectivity=8)
                for lbl in range(1, n_cc):
                    if int(st[lbl, cv2.CC_STAT_AREA]) >= min_chunk_px:
                        keep_extra |= (cc == lbl)
                if keep_extra.any():
                    r_back_px = max(0, int(round((r_halo_hi_mm - r_halo_med_mm) * eff_ppm)))
                    if r_back_px > 0:
                        k_back = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_back_px + 1, 2 * r_back_px + 1))
                        keep_extra = (
                            (cv2.dilate(keep_extra.astype(np.uint8), k_back) > 0)
                            & (edt_halo_mm >= r_halo_med_mm)
                            & (~art_inner)
                        )
            art_out = art_inner | keep_extra

    # For 0-halo / 1-halo die-cuts, exclude synthetic welded bottom banner & top ornament eyelet protrusions on L00/L01
    # so Check #9 aligns source_crop strictly to the hero artwork (never stretching across banner clouds or eyelet loops).
    if n_halos < 2:
        non_base_interior = np.zeros_like(base_m)
        if end_idx >= 3:
            for m in masks[2:end_idx]:
                non_base_interior |= (m > 0)

        if banner_u is not None:
            real_art_keep = (
                (non_base_interior | ((masks[1] > 0) & (~banner_u)))
                if n_halos == 0
                else non_base_interior
            )
            min_ban_area = max(16, int(round(0.35 * int(art_out.sum()))))
            cands: List[Tuple[int, np.ndarray]] = []
            cand_soft = _prune_stray_trim_slivers(art_out & (~(banner_u & (~real_art_keep))), real_art_keep)
            if int(cand_soft.sum()) >= min_ban_area and int((art_out & (~cand_soft)).sum()) > 0:
                cands.append((1, cand_soft))
            if n_halos == 0:
                r_plq = max(1, int(round(3.0 * eff_ppm)))
                k_plq = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_plq + 1, 2 * r_plq + 1))
                banner_outer = cv2.dilate(banner_u.astype(np.uint8), k_plq) > 0
                cand_full = _prune_stray_trim_slivers(art_out & (~(banner_outer & (~real_art_keep))), real_art_keep)
                if int(cand_full.sum()) >= min_ban_area and int((art_out & (~cand_full)).sum()) > 0:
                    cands.append((2, cand_full))
            if cands:
                if src_aspect is not None and float(src_aspect) > 0.0:
                    orig_err = _bbox_aspect_err(art_out, float(src_aspect))
                    best_m = art_out
                    best_err = orig_err
                    best_pri = 0
                    for pri, cm in cands:
                        cerr = _bbox_aspect_err(cm, float(src_aspect))
                        if cerr < best_err - 0.01 or (abs(cerr - best_err) <= 0.02 and pri > best_pri):
                            best_m = cm
                            best_err = cerr
                            best_pri = pri
                    art_out = best_m
                else:
                    art_out = cands[-1][1]

        if str(mode).strip().lower() == "diecut_ornament":
            eye_pt = _find_top_ornament_eyelet_hole(base_m, eff_ppm)
            if eye_pt is not None:
                ex, ey = eye_pt
                H_e, W_e = base_m.shape
                yy, xx = np.mgrid[0:H_e, 0:W_e]
                eye_boss = ((xx - ex) ** 2 + (yy - ey) ** 2) <= ((4.6 * eff_ppm) ** 2)
                eye_neck = (
                    (np.abs(xx - ex) <= (3.3 * eff_ppm))
                    & (yy >= (ey - 4.6 * eff_ppm))
                    & (yy <= (ey + 6.8 * eff_ppm))
                )
                eye_region = (eye_boss | eye_neck) & (~non_base_interior)
                cand_eye = _prune_stray_trim_slivers(art_out & (~eye_region), non_base_interior if non_base_interior.any() else None)
                if (
                    cand_eye.any()
                    and int(cand_eye.sum()) >= int(round(0.75 * int(art_out.sum())))
                    and int((art_out & (~cand_eye)).sum()) > 0
                ):
                    if src_aspect is None or float(src_aspect) <= 0.0:
                        art_out = cand_eye
                    elif _bbox_aspect_err(cand_eye, float(src_aspect)) < _bbox_aspect_err(art_out, float(src_aspect)) - 0.005:
                        art_out = cand_eye

    return art_out, n_halos


def _norm_color_hex(col: Any) -> str:
    """Normalize either a hex color string or a swatch metadata dict into an uppercase hex string."""
    if isinstance(col, dict):
        raw = col.get("swatch_hex") or col.get("orig_hex") or col.get("hex") or ""
    else:
        raw = "" if col is None else str(col)
    return str(raw).strip().upper()


def _is_uncraftable_high_freq_metrics(
    self_blur_de: Optional[float],
    micro_tv_de: Optional[float],
    axis_micro_tv_de: Optional[float],
    hf_edge_frac: Optional[float],
) -> bool:
    """Return True when CIELAB spatial-frequency metrics exceed physical Joy Xtra cuttable thresholds."""
    return bool(
        self_blur_de is not None
        and float(self_blur_de) >= HF_UNCRAFTABLE_SELF_BLUR_DE
        and (
            (micro_tv_de is not None and float(micro_tv_de) >= HF_UNCRAFTABLE_MICRO_TV_DE)
            or (axis_micro_tv_de is not None and float(axis_micro_tv_de) >= HF_UNCRAFTABLE_MICRO_TV_DE)
            or (hf_edge_frac is not None and float(hf_edge_frac) >= HF_UNCRAFTABLE_EDGE_FRAC)
        )
    )


def _compute_source_spatial_freq(
    lab_s_img: np.ndarray,
    fg: np.ndarray,
    ppm: float,
) -> Tuple[float, float, float, float, np.ndarray]:
    """Return (micro_tv_dE, axis_micro_tv_dE, high_freq_edge_frac, self_blur_dE, lab_cut_img) from source_rgb alone."""
    fg_h = fg[:, 1:] & fg[:, :-1]
    fg_v = fg[1:, :] & fg[:-1, :]
    n_h = int(fg_h.sum())
    n_v = int(fg_v.sum())
    if n_h + n_v > 0:
        dh = np.sqrt(np.sum((lab_s_img[:, 1:] - lab_s_img[:, :-1]) ** 2, axis=2))
        dv = np.sqrt(np.sum((lab_s_img[1:, :] - lab_s_img[:-1, :]) ** 2, axis=2))
        dh_sum = float(dh[fg_h].sum()) if n_h > 0 else 0.0
        dv_sum = float(dv[fg_v].sum()) if n_v > 0 else 0.0
        hf_cnt = (
            (int((dh[fg_h] > HF_EDGE_DE_THRESH).sum()) if n_h > 0 else 0)
            + (int((dv[fg_v] > HF_EDGE_DE_THRESH).sum()) if n_v > 0 else 0)
        )
        micro_tv_de = round((dh_sum + dv_sum) / float(n_h + n_v), 2)
        axis_micro_tv_de = round(
            max(dh_sum / float(n_h) if n_h > 0 else 0.0, dv_sum / float(n_v) if n_v > 0 else 0.0),
            2,
        )
        high_freq_edge_frac = round(float(hf_cnt) / float(n_h + n_v), 4)
    else:
        micro_tv_de = 0.0
        axis_micro_tv_de = 0.0
        high_freq_edge_frac = 0.0

    # Cuttable-scale floor (sigma_mm = HF_BLUR_SIGMA_MM): measures how severely physical blade-width blur destroys source detail
    eff_ppm = float(ppm) if float(ppm) > 0 else 5.0
    sigma_cut_px = max(1.0, HF_BLUR_SIGMA_MM * eff_ppm)
    lab_cut_img = cv2.GaussianBlur(lab_s_img, (0, 0), sigmaX=sigma_cut_px)
    self_blur_de = round(
        float(np.sqrt(np.sum((lab_s_img[fg] - lab_cut_img[fg]) ** 2, axis=1)).mean()),
        2,
    )
    return micro_tv_de, axis_micro_tv_de, high_freq_edge_frac, self_blur_de, lab_cut_img


def assert_cuttable_source_frequency(
    img_rgb: Any,
    w_mm: float,
    h_mm: float,
    ppm: float = 5.0,
) -> None:
    """Fast pre-compile guard rejecting extreme sub-millimeter checkerboards/pixel noise using canonical CIELAB thresholds."""
    if img_rgb is None:
        return
    arr = np.asarray(img_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr] * 3, axis=-1)
    if arr.ndim != 3 or arr.shape[2] < 3 or arr.shape[0] < 8 or arr.shape[1] < 8:
        return
    src_u8 = np.clip(arr[:, :, :3], 0, 255).astype(np.uint8)
    eff_ppm = float(ppm) if float(ppm) > 0 else 5.0
    avail_w = max(20.0, float(w_mm) - (10.0 if float(w_mm) >= 50.0 else 0.0))
    avail_h = max(20.0, float(h_mm) - (10.0 if float(h_mm) >= 50.0 else 0.0))
    sh, sw = src_u8.shape[:2]
    sc = min((avail_w * eff_ppm) / float(sw), (avail_h * eff_ppm) / float(sh))
    rw = max(8, int(round(sw * sc)))
    rh = max(8, int(round(sh * sc)))
    src_r = cv2.resize(src_u8, (rw, rh), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(src_r.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    micro_tv_de, axis_micro_tv_de, hf_edge_frac, self_blur_de, _ = _compute_source_spatial_freq(
        lab, np.ones((rh, rw), dtype=bool), eff_ppm
    )
    if _is_uncraftable_high_freq_metrics(self_blur_de, micro_tv_de, axis_micro_tv_de, hf_edge_frac):
        raise ValueError(UNCRAFTABLE_HIGH_FREQ_MSG)


_SHADOWBOX_BANNER_META_FLAGS = ("is_text_banner", "is_banner", "is_framed_banner", "is_greeting_plaque")
_SHADOWBOX_BANNER_ROLES = frozenset({
    "custom_text_greeting_letters",
    "greeting_plaque",
    "greeting_letters",
    "text_banner",
    "framed_banner",
})


def _has_banner_metadata(item: Any) -> bool:
    """Return True if a placement or swatch metadata dict explicitly marks a synthetic banner/plaque layer."""
    if not isinstance(item, dict):
        return False
    if any(bool(item.get(k)) for k in _SHADOWBOX_BANNER_META_FLAGS):
        return True
    role = str(item.get("role") or "").strip().lower()
    return role in _SHADOWBOX_BANNER_ROLES


def _is_welded_shadowbox_plaque_pair(
    plaque_m: np.ndarray,
    text_m: np.ndarray,
    pad_px: int,
    ppm: float,
    *,
    plaque_col: str = "",
    text_col: str = "",
    text_pl: Optional[Dict[str, Any]] = None,
    explicit_text: bool = False,
) -> bool:
    """Return True when (plaque_m, text_m) matches a welded shadowbox lower-aperture greeting plaque + cut-letter pair."""
    pm = plaque_m > 0
    tm = text_m > 0
    if pm.shape != tm.shape or not pm.any() or not tm.any():
        return False
    H, W = pm.shape
    eff_ppm = float(ppm) if float(ppm) > 0.0 else 5.0
    p = max(0, int(pad_px)) if (int(pad_px) > 0 and H > 2 * int(pad_px) and W > 2 * int(pad_px)) else 0
    ih, iw = H - 2 * p, W - 2 * p
    if ih < 16 or iw < 16:
        return False
    if bool(pm[0, :].any() or pm[-1, :].any() or pm[:, 0].any() or pm[:, -1].any()):
        return False
    plq_px = int(pm.sum())
    txt_px = int(tm.sum())
    if p > 0 and float(pm[p:H - p, p:W - p].sum()) / float(plq_px) < 0.98:
        return False
    area_frac = float(plq_px) / float(ih * iw)
    if not (0.002 <= area_frac <= 0.42):
        return False
    if plaque_col and text_col and plaque_col == text_col:
        return False
    if isinstance(text_pl, dict):
        tbond = str(text_pl.get("bonding") or "").strip().upper()
        if tbond and tbond != "FLAT_GLUE":
            return False

    plq_cc = int(cv2.connectedComponentsWithStats(pm.astype(np.uint8), connectivity=8)[0] - 1)
    if plq_cc != 1:
        return False
    txt_cc = int(cv2.connectedComponentsWithStats(tm.astype(np.uint8), connectivity=8)[0] - 1)
    tm_holes = binary_fill_holes(tm) & (~tm)
    hole_px = int(tm_holes.sum())
    n_tm_holes = (
        int(cv2.connectedComponentsWithStats(tm_holes.astype(np.uint8), connectivity=8)[0] - 1)
        if hole_px > 0
        else 0
    )
    is_stencil_cand = bool(txt_cc == 1 and n_tm_holes >= (1 if explicit_text else 2))
    if not is_stencil_cand and txt_cc < (1 if explicit_text else 2):
        return False

    hole_frac = float((binary_fill_holes(pm) & (~pm)).sum()) / float(plq_px)
    if hole_frac > 0.01:
        return False

    ys, xs = np.where(pm)
    y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
    bw, bh = x1 - x0, y1 - y0
    if bw < 4 or bh < 4 or (float(bw) / float(bh)) < 0.75:
        return False
    crop = pm[y0:y1, x0:x1]
    rect_fill = float(plq_px) / float(bw * bh)
    lr_sym = float((crop & crop[:, ::-1]).sum()) / float(max(1, int((crop | crop[:, ::-1]).sum())))
    ud_sym = float((crop & crop[::-1, :]).sum()) / float(max(1, int((crop | crop[::-1, :]).sum())))
    if rect_fill < 0.76 or lr_sym < 0.92 or ud_sym < 0.92:
        return False
    cnts, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    cnt = max(cnts, key=cv2.contourArea)
    hull_a = float(cv2.contourArea(cv2.convexHull(cnt)))
    if hull_a <= 0.0 or (float(cv2.contourArea(cnt)) / hull_a) < 0.94:
        return False

    cx_norm = ((x0 + x1) * 0.5 - float(p)) / float(iw)
    cy_norm = ((y0 + y1) * 0.5 - float(p)) / float(ih)
    if abs(cx_norm - 0.5) > 0.08 or cy_norm < 0.55:
        return False

    contain = float((tm & pm).sum()) / float(txt_px)
    txt_fill = float(txt_px) / float(plq_px)
    r_er = max(1, int(round(0.8 * eff_ppm)))
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_er + 1, 2 * r_er + 1))
    pm_er = cv2.erode(pm.astype(np.uint8), k_er) > 0
    min_m = max(1, int(round(0.8 * eff_ppm)))

    if is_stencil_cand:
        # Single-piece stencil-window plaque: outer contour matches backing edge-to-edge while letter cutout holes sit inset inside pm
        hole_fill = float(hole_px) / float(plq_px)
        if contain < 0.95 or not (0.25 <= txt_fill <= 0.97) or not (0.03 <= hole_fill <= 0.72):
            return False
        if not explicit_text and plaque_col and text_col:
            p_rgb = _parse_hex_rgb(plaque_col)
            t_rgb = _parse_hex_rgb(text_col)
            lab_pair = cv2.cvtColor(
                np.array([[p_rgb, t_rgb]], dtype=np.float32) / 255.0,
                cv2.COLOR_RGB2Lab,
            )[0]
            bg_l = float(lab_pair[0, 0])
            fg_l = float(lab_pair[1, 0])
            de_pt = float(np.linalg.norm(lab_pair[0] - lab_pair[1]))
            if bg_l > 45.0 or fg_l <= bg_l or de_pt < 30.0:
                return False
        if not pm_er.any() or (float((tm_holes & pm_er).sum()) / float(max(1, hole_px))) < 0.95:
            return False
        hys, hxs = np.where(tm_holes)
        hy0, hy1, hx0, hx1 = int(hys.min()), int(hys.max()) + 1, int(hxs.min()), int(hxs.max()) + 1
        if (hx0 - x0) < min_m or (x1 - hx1) < min_m or (hy0 - y0) < min_m or (y1 - hy1) < min_m:
            return False
        return True

    if contain < 0.97 or not (0.04 <= txt_fill <= 0.75):
        return False
    if not pm_er.any() or (float((tm & pm_er).sum()) / float(txt_px)) < 0.95:
        return False

    tys, txs = np.where(tm)
    ty0, ty1, tx0, tx1 = int(tys.min()), int(tys.max()) + 1, int(txs.min()), int(txs.max()) + 1
    if (tx0 - x0) < min_m or (x1 - tx1) < min_m or (ty0 - y0) < min_m or (y1 - ty1) < min_m:
        return False
    return True


def _resolve_shadowbox_banner_exclusion(
    masks: List[Any],
    n_interior: int,
    pad_px: int,
    ppm: float,
    mode: str,
    *,
    colors: Optional[List[Any]] = None,
    placements: Optional[List[Dict[str, Any]]] = None,
    custom_text: Optional[str] = None,
    banner_layers: Optional[Union[int, Sequence[int]]] = None,
) -> Tuple[Tuple[int, ...], Optional[np.ndarray]]:
    """Return (excluded_interior_indices, plaque_union_mask) for welded shadowbox greeting plaque/letter layers."""
    norm_mode = str(mode or "").strip().lower()
    if norm_mode in ("diecut_cake_topper", "diecut_ornament", "led_lightbox") or n_interior < 2:
        return (), None

    pl_by_idx: Dict[int, Dict[str, Any]] = {}
    for pos, pl in enumerate(placements or ()):
        if isinstance(pl, dict):
            pl_by_idx[int(pl.get("layer_idx", pos))] = pl

    explicit_idxs: set[int] = set()
    if isinstance(banner_layers, int) and not isinstance(banner_layers, bool):
        if banner_layers > 0:
            for k in range(max(1, n_interior - int(banner_layers)), n_interior):
                explicit_idxs.add(k)
    elif banner_layers is not None:
        for raw_i in banner_layers:
            idx = int(raw_i)
            if 1 <= idx < n_interior:
                explicit_idxs.add(idx)

    for k in range(1, n_interior):
        if _has_banner_metadata(pl_by_idx.get(k)) or (
            colors is not None and k < len(colors) and _has_banner_metadata(colors[k])
        ):
            explicit_idxs.add(k)

    # If only the top interior letter layer is metadata-tagged, include its immediate welded plaque host if nested
    if (
        n_interior >= 3
        and (n_interior - 1) in explicit_idxs
        and (n_interior - 2) not in explicit_idxs
    ):
        plq_i, txt_i = n_interior - 2, n_interior - 1
        pm_chk = masks[plq_i] > 0
        tm_chk = masks[txt_i] > 0
        txt_pl = pl_by_idx.get(txt_i)
        if (
            (isinstance(txt_pl, dict) and txt_pl.get("mount_host_layer") == plq_i)
            or (
                tm_chk.any()
                and pm_chk.any()
                and not bool(pm_chk[0, :].any() or pm_chk[-1, :].any() or pm_chk[:, 0].any() or pm_chk[:, -1].any())
                and float((tm_chk & pm_chk).sum()) / float(tm_chk.sum()) >= 0.97
            )
        ):
            explicit_idxs.add(plq_i)

    if explicit_idxs:
        excl = tuple(sorted(i for i in explicit_idxs if 1 <= i < n_interior))
        if excl and len(excl) < n_interior:
            u = np.zeros_like(masks[0] > 0, dtype=bool)
            for idx in excl:
                u |= (masks[idx] > 0)
            return excl, (u if u.any() else None)
        return (), None

    if custom_text is not None and not str(custom_text).strip():
        return (), None

    explicit_text = bool(custom_text is not None and str(custom_text).strip())
    if (norm_mode == "shadowbox_framed" or (explicit_text and norm_mode == "")) and n_interior >= 3:
        plq_i, txt_i = n_interior - 2, n_interior - 1
        plq_col = _norm_color_hex(colors[plq_i]) if (colors is not None and plq_i < len(colors)) else ""
        txt_col = _norm_color_hex(colors[txt_i]) if (colors is not None and txt_i < len(colors)) else ""
        if _is_welded_shadowbox_plaque_pair(
            masks[plq_i],
            masks[txt_i],
            pad_px=pad_px,
            ppm=ppm,
            plaque_col=plq_col,
            text_col=txt_col,
            text_pl=pl_by_idx.get(txt_i),
            explicit_text=explicit_text,
        ):
            u = (masks[plq_i] > 0) | (masks[txt_i] > 0)
            return (plq_i, txt_i), (u if u.any() else None)

    return (), None


def _compute_source_fg_de(
    masks: List[Any],
    colors: Optional[List[Any]],
    source_rgb: Any,
    pad_px: int = 0,
    pinned_tail: int = 0,
    frame_tail: Optional[int] = None,
    ppm: float = 5.0,
    mode: str = "",
    compute_gamut: bool = True,
    *,
    placements: Optional[List[Dict[str, Any]]] = None,
    custom_text: Optional[str] = None,
    banner_layers: Optional[Union[int, Sequence[int]]] = None,
) -> Optional[Dict[str, Any]]:
    """Return CIELAB spatial micro-variation metrics and (when compute_gamut=True) gamut fidelity inside artwork fg."""
    src_arr = np.asarray(source_rgb)
    if src_arr.ndim == 2:
        src_arr = np.stack([src_arr] * 3, axis=-1)
    elif src_arr.ndim != 3 or src_arr.shape[2] < 3 or src_arr.shape[0] < 2 or src_arr.shape[1] < 2:
        return None
    src_u8 = np.clip(src_arr[:, :, :3], 0, 255).astype(np.uint8)

    H, W = masks[0].shape
    want_gamut = bool(compute_gamut and colors)
    n_use = min(len(masks), len(colors)) if want_gamut else len(masks)
    if n_use == 0:
        return None
    pt = max(0, int(pinned_tail))
    end_idx = max(1, n_use - pt) if pt > 0 else n_use

    comp_in: Optional[np.ndarray] = None
    banner_excl_idxs: Tuple[int, ...] = ()
    p = max(0, int(pad_px))
    if p > 0 and H > 2 * p and W > 2 * p:
        base_in = masks[0][p:H - p, p:W - p] > 0
        ih, iw = base_in.shape[:2]
        frame_u = np.zeros((ih, iw), dtype=bool)
        if frame_tail is not None:
            ft = max(0, min(int(frame_tail), max(0, n_use - 1)))
            if ft > 0:
                # Deterministically exclude caller-declared trailing MatFrame/bevel sheets (topmost ft layers).
                for k in range(n_use - ft, n_use):
                    frame_u |= (masks[k][p:H - p, p:W - p] > 0)
            n_frame_layers = ft
            n_interior_raw = max(1, n_use - n_frame_layers - pt)
        else:
            # Fallback heuristic for direct callers omitting frame_tail (scan from top of non-pinned stack or full stack)
            end_heur = max(1, n_use - pt) if pt > 0 else n_use
            rim_w = max(1, min(5, ih // 4, iw // 4))
            n_frame_layers = 0
            for k in range(end_heur - 1, 0, -1):
                mi = masks[k][p:H - p, p:W - p] > 0
                rim = (mi[:rim_w, :].mean() + mi[-rim_w:, :].mean() + mi[:, :rim_w].mean() + mi[:, -rim_w:].mean()) / 4.0
                if rim >= 0.85 and float(mi.mean()) < 0.75:
                    frame_u |= mi
                    n_frame_layers += 1
                else:
                    break
            n_interior_raw = max(1, end_heur - n_frame_layers)
        banner_excl_idxs, banner_plaque_full = _resolve_shadowbox_banner_exclusion(
            masks,
            n_interior_raw,
            p,
            ppm,
            mode,
            colors=colors,
            placements=placements,
            custom_text=custom_text,
            banner_layers=banner_layers,
        )
        banner_excl_set = set(banner_excl_idxs)
        if want_gamut:
            comp = np.full((H, W, 3), 255, dtype=np.uint8)
            for k in range(n_interior_raw):
                if k in banner_excl_set:
                    continue
                comp[masks[k] > 0] = _parse_hex_rgb(_norm_color_hex(colors[k]))
            comp_in = comp[p:H - p, p:W - p]
        # Align with fit_image_to_interior() AND restrict fg to the unpadded source bbox so bleed margins never add phantom dE
        src_r = fit_image_to_interior(src_u8, float(iw), float(ih), ppm=1.0)
        src_h, src_w = src_u8.shape[:2]
        fit_scale = min(iw / float(max(1, src_w)), ih / float(max(1, src_h)))
        nw = max(1, min(iw, int(round(src_w * fit_scale))))
        nh = max(1, min(ih, int(round(src_h * fit_scale))))
        ox = (iw - nw) // 2
        oy = (ih - nh) // 2
        in_src_rect = np.zeros((ih, iw), dtype=bool)
        in_src_rect[oy:oy + nh, ox:ox + nw] = True
        ap_full = (~frame_u) & base_in
        ap_src = ap_full & in_src_rect
        if int(ap_src.sum()) >= max(16, int(0.05 * int(base_in.sum()))):
            fg = ap_src
        elif int(ap_full.sum()) >= max(16, int(0.10 * int(base_in.sum()))):
            fg = ap_full
        else:
            fg = base_in
        if banner_plaque_full is not None:
            plaque_in = banner_plaque_full[p:H - p, p:W - p]
            fg_no_plaque = fg & (~plaque_in)
            if int(fg_no_plaque.sum()) >= max(16, int(0.15 * int(fg.sum()))):
                fg = fg_no_plaque
        n_interior = max(1, n_interior_raw - len(banner_excl_set))
    else:
        base_m = masks[0] > 0
        if not base_m.any():
            return None
        edge_px = np.concatenate([src_u8[0, :, :], src_u8[-1, :, :], src_u8[:, 0, :], src_u8[:, -1, :]], axis=0)
        is_diecut_shape = (
            float(base_m.mean()) < 0.92
            or not (bool(base_m[0, 0]) and bool(base_m[0, -1]) and bool(base_m[-1, 0]) and bool(base_m[-1, -1]))
        )
        is_diecut_mode = str(mode).strip().lower() in ("diecut_cake_topper", "diecut_ornament")
        is_diecut_src = is_diecut_shape and (is_diecut_mode or float(edge_px.std(axis=0).max()) < 22.0)
        if is_diecut_src:
            comp: Optional[np.ndarray] = None
            if want_gamut:
                comp = np.full((H, W, 3), 255, dtype=np.uint8)
                for m, col in zip(masks[:end_idx], colors[:end_idx]):
                    comp[m > 0] = _parse_hex_rgb(_norm_color_hex(col))
            eff_ppm_dc = float(ppm) if float(ppm) > 0 else 5.0
            target_max_mm = max(25.0, float(max(W, H)) / eff_ppm_dc)
            src_crop, src_hero_crop = _extract_diecut_source_hero(src_u8, edge_px, target_max_mm)
            src_aspect = float(src_crop.shape[1]) / float(max(1, src_crop.shape[0]))
            art_u, n_halos = _resolve_diecut_artwork_mask(
                masks,
                end_idx,
                n_use,
                pinned_tail,
                eff_ppm_dc,
                mode=mode,
                src_aspect=src_aspect,
            )
            ys_m, xs_m = np.where(art_u)
            y0, y1, x0, x1 = int(ys_m.min()), int(ys_m.max()) + 1, int(xs_m.min()), int(xs_m.max()) + 1
            ih, iw = y1 - y0, x1 - x0
            if comp is not None:
                comp_in = comp[y0:y1, x0:x1]
            src_r = cv2.resize(src_crop, (iw, ih), interpolation=cv2.INTER_AREA)
            src_hero_r = cv2.resize(src_hero_crop.astype(np.uint8), (iw, ih), interpolation=cv2.INTER_NEAREST) > 0
            # Score every source-hero pixel inside base_m so amputated limbs/dropped regions on L01 remain caught
            # while leaked cream halo pixels and background cavities outside the hero silhouette stay excluded.
            fg = src_hero_r & base_m[y0:y1, x0:x1]
            if not fg.any():
                fg = art_u[y0:y1, x0:x1] & base_m[y0:y1, x0:x1]
            n_interior = max(1, end_idx - n_halos)
        else:
            n_frame_layers = max(0, min(int(frame_tail), max(0, n_use - 1))) if (frame_tail is not None and int(frame_tail) > 0) else 0
            n_interior_raw = max(1, n_use - n_frame_layers - pt)
            banner_excl_idxs, banner_plaque_full = _resolve_shadowbox_banner_exclusion(
                masks,
                n_interior_raw,
                0,
                ppm,
                mode,
                colors=colors,
                placements=placements,
                custom_text=custom_text,
                banner_layers=banner_layers,
            )
            banner_excl_set = set(banner_excl_idxs)
            if want_gamut:
                comp = np.full((H, W, 3), 255, dtype=np.uint8)
                for k in range(n_interior_raw):
                    if k in banner_excl_set:
                        continue
                    comp[masks[k] > 0] = _parse_hex_rgb(_norm_color_hex(colors[k]))
                comp_in = comp
            fg = base_m
            if n_frame_layers > 0:
                frame_u = np.zeros_like(base_m, dtype=bool)
                for k in range(n_interior_raw, end_idx):
                    frame_u |= (masks[k] > 0)
                ap_m = base_m & (~frame_u)
                if int(ap_m.sum()) >= max(16, int(0.10 * int(base_m.sum()))):
                    fg = ap_m
            if banner_plaque_full is not None:
                fg_no_plaque = fg & (~banner_plaque_full)
                if int(fg_no_plaque.sum()) >= max(16, int(0.15 * int(fg.sum()))):
                    fg = fg_no_plaque
            src_r = cv2.resize(src_u8, (W, H), interpolation=cv2.INTER_AREA)
            n_interior = max(1, n_interior_raw - len(banner_excl_set))

    if not fg.any():
        return None
    lab_s_img = cv2.cvtColor(src_r.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    micro_tv_de, axis_micro_tv_de, high_freq_edge_frac, self_blur_de, lab_cut_img = _compute_source_spatial_freq(
        lab_s_img, fg, ppm
    )

    raw_de: Optional[float] = None
    gamut_de: Optional[float] = None
    focal_de: Optional[float] = None
    edge_de: Optional[float] = None
    edge_ret: Optional[float] = None
    source_cuttable_de: Optional[float] = None
    focal_cuttable_de: Optional[float] = None
    edge_cuttable_de: Optional[float] = None
    interior_unique_colors: Optional[int] = None
    interior_dominant_share: Optional[float] = None
    if want_gamut and comp_in is not None:
        fg_rgb = comp_in[fg]
        if len(fg_rgb) > 0:
            packed_rgb = (
                (fg_rgb[:, 0].astype(np.int32) << 16)
                | (fg_rgb[:, 1].astype(np.int32) << 8)
                | fg_rgb[:, 2].astype(np.int32)
            )
            _, counts_rgb = np.unique(packed_rgb, return_counts=True)
            interior_unique_colors = int(len(counts_rgb))
            interior_dominant_share = round(float(counts_rgb.max()) / float(len(fg_rgb)), 4)
        else:
            interior_unique_colors = 0
            interior_dominant_share = 0.0
        lab_c_img = cv2.cvtColor(comp_in.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
        raw_de, gamut_de, focal_de, edge_de, edge_ret = _eval_lab_gamut_metrics(lab_s_img, lab_c_img, fg)
        if self_blur_de >= 12.0:
            _r_c, source_cuttable_de, focal_cuttable_de, edge_cuttable_de, _er_c = _eval_lab_gamut_metrics(
                lab_cut_img,
                lab_c_img,
                fg,
            )

    return {
        "source_fg_dE": raw_de,
        "source_gamut_dE": gamut_de,
        "focal_gamut_dE": focal_de,
        "edge_gamut_dE": edge_de,
        "edge_retention": edge_ret,
        "source_micro_tv_dE": micro_tv_de,
        "source_axis_micro_tv_dE": axis_micro_tv_de,
        "high_freq_edge_frac": high_freq_edge_frac,
        "source_self_blur_dE": self_blur_de,
        "source_cuttable_dE": source_cuttable_de,
        "focal_cuttable_dE": focal_cuttable_de,
        "edge_cuttable_dE": edge_cuttable_de,
        "interior_unique_colors": interior_unique_colors,
        "interior_dominant_share": interior_dominant_share,
        "shadowbox_banner_excluded_layers": list(banner_excl_idxs),
        "n_interior": int(n_interior),
    }


def _has_cohesive_focal_lab_contrast(
    src_u8: np.ndarray,
    region_mask: Optional[np.ndarray] = None,
) -> bool:
    """Return True if src_u8 has broad RGB variation OR a cohesive LAB-contrasting focal subject (>=0.12% area)."""
    if src_u8.ndim != 3 or src_u8.shape[2] < 3 or src_u8.shape[0] < 2 or src_u8.shape[1] < 2:
        return True
    src_f = src_u8.astype(np.float32)
    if region_mask is not None:
        rm_b = region_mask > 0
        if int(rm_b.sum()) < 16:
            return False
        px = src_f[rm_b]
        p_lo = np.percentile(px, 0.5, axis=0)
        p_hi = np.percentile(px, 99.5, axis=0)
        rgb_span = float(np.max(p_hi - p_lo))
        rgb_std = float(px.std(axis=0).max())
    else:
        rm_b = None
        p_lo = np.percentile(src_f, 0.5, axis=(0, 1))
        p_hi = np.percentile(src_f, 99.5, axis=(0, 1))
        rgb_span = float(np.max(p_hi - p_lo))
        rgb_std = float(src_f.std(axis=(0, 1)).max())
    if rgb_span >= 20.0 and rgb_std >= 4.0:
        return True

    # Cohesive focal LAB check catches small (<0.5%) cuttable subjects where p99.5 - p0.5 collapses to 0
    h, w = src_u8.shape[:2]
    max_dim = max(h, w)
    if max_dim > 400:
        sc = 400.0 / float(max_dim)
        nw = max(2, int(round(w * sc)))
        nh = max(2, int(round(h * sc)))
        work_u8 = cv2.resize(src_u8, (nw, nh), interpolation=cv2.INTER_AREA)
        rm_w = cv2.resize(rm_b.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0 if rm_b is not None else None
    else:
        work_u8 = src_u8
        rm_w = rm_b
    lab = cv2.cvtColor(work_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)
    if rm_w is not None:
        if int(rm_w.sum()) < 16:
            return False
        med_lab = np.median(lab[rm_w], axis=0)
        de = np.linalg.norm(lab - med_lab[None, None, :], axis=2)
        focal = (de >= 12.0) & rm_w
        total_px = int(rm_w.sum())
    else:
        med_lab = np.median(lab.reshape(-1, 3), axis=0)
        de = np.linalg.norm(lab - med_lab[None, None, :], axis=2)
        focal = de >= 12.0
        total_px = int(work_u8.shape[0] * work_u8.shape[1])
    min_area = max(36, int(round(0.0012 * float(total_px))))
    if int(focal.sum()) < min_area:
        return False
    n_cc, _, st, _ = cv2.connectedComponentsWithStats(focal.astype(np.uint8), connectivity=8)
    for lbl in range(1, n_cc):
        if (
            int(st[lbl, cv2.CC_STAT_AREA]) >= min_area
            and int(st[lbl, cv2.CC_STAT_WIDTH]) >= 6
            and int(st[lbl, cv2.CC_STAT_HEIGHT]) >= 6
        ):
            return True
    return False


def _source_rgb_is_non_uniform(source_rgb: Optional[Any]) -> Tuple[bool, Optional[np.ndarray]]:
    """Return (is_non_uniform, src_u8_rgb) distinguishing real artwork from blank single-color/flat squares."""
    if source_rgb is None:
        return True, None
    src_arr = np.asarray(source_rgb)
    if src_arr.ndim == 2:
        src_arr = np.stack([src_arr] * 3, axis=-1)
    elif src_arr.ndim != 3 or src_arr.shape[2] < 3 or src_arr.shape[0] < 2 or src_arr.shape[1] < 2:
        return True, None
    src_u8 = np.clip(src_arr[:, :, :3], 0, 255).astype(np.uint8)
    return _has_cohesive_focal_lab_contrast(src_u8), src_u8


def _is_empty_led_frame_bezel(
    mask_in: np.ndarray,
    base_in: np.ndarray,
    src_u8: Optional[np.ndarray],
) -> bool:
    """Return True if a single candidate LED sheet is merely an empty outer frame bezel over non-uniform artwork."""
    ih, iw = mask_in.shape[:2]
    if ih < 8 or iw < 8:
        return False
    rim_w = max(1, min(5, ih // 4, iw // 4))
    rim = (
        float(mask_in[:rim_w, :].mean())
        + float(mask_in[-rim_w:, :].mean())
        + float(mask_in[:, :rim_w].mean())
        + float(mask_in[:, -rim_w:].mean())
    ) / 4.0
    if rim < 0.90:
        return False
    open_m = (~mask_in) & base_in
    open_px = int(open_m.sum())
    if open_px < max(16, int(0.15 * ih * iw)):
        return False
    n_cc, cc, st, _ = cv2.connectedComponentsWithStats(open_m.astype(np.uint8), connectivity=8)
    if n_cc <= 1:
        return False
    areas = st[1:, cv2.CC_STAT_AREA]
    main_lbl = 1 + int(np.argmax(areas))
    main_area = int(areas[main_lbl - 1])
    if float(main_area) / float(open_px) < 0.96:
        return False
    main_open = cc == main_lbl
    cnts, _ = cv2.findContours(main_open.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return False
    cnt = max(cnts, key=cv2.contourArea)
    hull_area = float(cv2.contourArea(cv2.convexHull(cnt)))
    solidity = float(cv2.contourArea(cnt)) / max(hull_area, 1e-6)
    if solidity < 0.92:
        return False
    lr_inter = int((main_open & main_open[:, ::-1]).sum())
    lr_union = int((main_open | main_open[:, ::-1]).sum())
    if float(lr_inter) / float(max(1, lr_union)) < 0.95:
        return False
    x0 = int(st[main_lbl, cv2.CC_STAT_LEFT])
    y0 = int(st[main_lbl, cv2.CC_STAT_TOP])
    bw = int(st[main_lbl, cv2.CC_STAT_WIDTH])
    bh = int(st[main_lbl, cv2.CC_STAT_HEIGHT])
    if bw < 0.50 * iw or bh < 0.50 * ih:
        return False
    cx = (x0 + 0.5 * bw) / float(iw)
    cy = (y0 + 0.5 * bh) / float(ih)
    if abs(cx - 0.5) > 0.06 or abs(cy - 0.5) > 0.08:
        return False
    if src_u8 is not None:
        src_r_u8 = cv2.resize(src_u8, (iw, ih), interpolation=cv2.INTER_AREA)
        if not _has_cohesive_focal_lab_contrast(src_r_u8, main_open):
            return False
    return True


def _compute_led_artwork_metrics(
    masks: Optional[List[Any]],
    source_rgb: Optional[Any] = None,
    pad_px: int = 0,
    pinned_tail: int = 0,
    frame_tail: Optional[int] = None,
) -> Dict[str, Any]:
    """Verify non-uniform LED lightbox builds contain >=1 interior artwork cutout layer (>=1.0% aperture diff)."""
    src_non_uniform, src_u8 = _source_rgb_is_non_uniform(source_rgb)
    if not masks:
        return {
            "led_interior_artwork_layers": 0,
            "led_artwork_diff_pct": 0.0,
            "led_blank_artwork": bool(src_non_uniform),
        }
    n_m = len(masks)
    pt = max(0, int(pinned_tail))
    H, W = masks[0].shape
    p = max(0, int(pad_px))
    use_pad = p > 0 and H > 2 * p and W > 2 * p
    sl = (slice(p, H - p), slice(p, W - p)) if use_pad else (slice(0, H), slice(0, W))
    base_in = masks[0][sl] > 0
    if not base_in.any():
        return {
            "led_interior_artwork_layers": 0,
            "led_artwork_diff_pct": 0.0,
            "led_blank_artwork": bool(src_non_uniform),
        }

    frame_u = np.zeros_like(base_in, dtype=bool)
    if frame_tail is not None:
        ft = max(0, min(int(frame_tail), max(0, n_m - 1)))
        if ft > 0:
            for k in range(n_m - ft, n_m):
                frame_u |= (masks[k][sl] > 0)
            art_end = max(1, n_m - ft - pt)
        else:
            # Explicitly frameless (frame_tail=0): no outer bezel exists; keep all artwork layers before pinned_tail
            art_end = max(1, n_m - pt)
    else:
        end_idx = max(1, n_m - pt) if pt > 0 else n_m
        if end_idx == 2 and _is_empty_led_frame_bezel(masks[1][sl] > 0, base_in, src_u8):
            # Direct caller omitted frame_tail: preserve empty-bezel heuristic for synthetic framed negative tests
            frame_u |= (masks[1][sl] > 0)
            art_end = 1
        else:
            art_end = end_idx

    ap_in = (~frame_u) & base_in if frame_u.any() else base_in
    ap_px = int(ap_in.sum())
    if ap_px <= 0:
        ap_in = base_in
        ap_px = int(ap_in.sum())

    art_layers = 0
    max_diff_pct = 0.0
    for k in range(1, art_end):
        m_in = masks[k][sl] > 0
        solid_px = int(np.count_nonzero(m_in & ap_in))
        open_px = ap_px - solid_px
        diff_pct = 100.0 * min(float(solid_px), float(open_px)) / float(ap_px)
        if diff_pct > max_diff_pct:
            max_diff_pct = diff_pct
        if diff_pct >= 1.0:
            art_layers += 1

    return {
        "led_interior_artwork_layers": int(art_layers),
        "led_artwork_diff_pct": round(float(max_diff_pct), 2),
        "led_blank_artwork": bool(src_non_uniform and (art_layers == 0 or max_diff_pct < 1.0 or art_end <= 1)),
    }


def _compute_visual_sanity(
    masks: Optional[List[Any]],
    colors: Optional[List[Any]],
    source_rgb: Optional[Any] = None,
    pad_px: int = 0,
    allow_color_shift: bool = False,
    is_led: bool = False,
    pinned_tail: int = 0,
    frame_tail: Optional[int] = None,
    ppm: float = 5.0,
    mode: str = "",
    *,
    placements: Optional[List[Dict[str, Any]]] = None,
    custom_text: Optional[str] = None,
    banner_layers: Optional[Union[int, Sequence[int]]] = None,
) -> Tuple[Dict[str, Any], Optional[int]]:
    """Compute structural/chromatic sanity telemetry and interior layer count for gamut gating."""
    uniq = len({h for h in (_norm_color_hex(c) for c in (colors or [])) if h})
    if not masks:
        out_empty: Dict[str, Any] = {
            "non_empty_layers": 0,
            "unique_swatches": int(uniq) if not is_led else 0,
            "foreground_coverage_pct": 0.0,
            "source_fg_dE": None,
            "source_gamut_dE": None,
            "focal_gamut_dE": None,
            "edge_gamut_dE": None,
            "edge_retention": None,
            "source_micro_tv_dE": None,
            "source_axis_micro_tv_dE": None,
            "high_freq_edge_frac": None,
            "source_self_blur_dE": None,
            "source_cuttable_dE": None,
            "focal_cuttable_dE": None,
            "edge_cuttable_dE": None,
            "interior_unique_colors": None,
            "interior_dominant_share": None,
            "shadowbox_banner_excluded_layers": [],
            "led_interior_artwork_layers": None,
            "led_artwork_diff_pct": None,
            "led_blank_artwork": False,
        }
        if is_led:
            out_empty.update(
                _compute_led_artwork_metrics(
                    None,
                    source_rgb=source_rgb,
                    pad_px=pad_px,
                    pinned_tail=pinned_tail,
                    frame_tail=frame_tail,
                )
            )
        return out_empty, None
    non_empty = sum(1 for m in masks if np.any(m > 0))
    base_px = max(1, int(np.count_nonzero(masks[0] > 0)))
    if len(masks) > 1:
        fg_union = np.zeros_like(masks[0], dtype=bool)
        for m in masks[1:]:
            fg_union |= (m > 0)
        fg_cov = round(100.0 * float(np.count_nonzero(fg_union & (masks[0] > 0))) / float(base_px), 1)
    else:
        fg_cov = 100.0
    out_metrics: Dict[str, Any] = {
        "non_empty_layers": int(non_empty),
        "unique_swatches": int(uniq),
        "foreground_coverage_pct": float(fg_cov),
        "source_fg_dE": None,
        "source_gamut_dE": None,
        "focal_gamut_dE": None,
        "edge_gamut_dE": None,
        "edge_retention": None,
        "source_micro_tv_dE": None,
        "source_axis_micro_tv_dE": None,
        "high_freq_edge_frac": None,
        "source_self_blur_dE": None,
        "source_cuttable_dE": None,
        "focal_cuttable_dE": None,
        "edge_cuttable_dE": None,
        "interior_unique_colors": None,
        "interior_dominant_share": None,
        "shadowbox_banner_excluded_layers": [],
        "led_interior_artwork_layers": None,
        "led_artwork_diff_pct": None,
        "led_blank_artwork": False,
    }
    if is_led:
        out_metrics.update(
            _compute_led_artwork_metrics(
                masks,
                source_rgb=source_rgb,
                pad_px=pad_px,
                pinned_tail=pinned_tail,
                frame_tail=frame_tail,
            )
        )
    # Always compute source-only spatial-frequency metrics regardless of allow_color_shift / is_led;
    # allow_color_shift waives ONLY color-gamut fidelity ceilings against CARDSTOCK_72.
    n_interior: Optional[int] = None
    if source_rgb is not None:
        compute_gamut = bool(colors and (not allow_color_shift) and (not is_led))
        de_res = _compute_source_fg_de(
            masks,
            colors if compute_gamut else None,
            source_rgb,
            pad_px=pad_px,
            pinned_tail=pinned_tail,
            frame_tail=frame_tail,
            ppm=ppm,
            mode=mode,
            compute_gamut=compute_gamut,
            placements=placements,
            custom_text=custom_text,
            banner_layers=banner_layers,
        )
        if de_res is not None:
            if compute_gamut:
                n_interior = int(de_res["n_interior"])
            for k_m in (
                "source_fg_dE",
                "source_gamut_dE",
                "focal_gamut_dE",
                "edge_gamut_dE",
                "edge_retention",
                "source_micro_tv_dE",
                "source_axis_micro_tv_dE",
                "high_freq_edge_frac",
                "source_self_blur_dE",
                "source_cuttable_dE",
                "focal_cuttable_dE",
                "edge_cuttable_dE",
                "interior_unique_colors",
                "interior_dominant_share",
                "shadowbox_banner_excluded_layers",
            ):
                out_metrics[k_m] = de_res[k_m]
    return out_metrics, n_interior


def _audit_post_svg_foam_physics(
    svg_masks: List[np.ndarray],
    placements: List[Dict[str, Any]],
    is_led: bool = False,
    ppm: float = 4.0,
    has_frame: bool = False,
    issues_out: Optional[List[str]] = None,
    *,
    zone_foam_mm: float = DEFAULT_ZONE_FOAM_MM,
    sub_stack_bondings: Optional[Sequence[str]] = None,
    layer_meta: Optional[Sequence[Dict[str, Any]]] = None,
    colors: Optional[List[Any]] = None,
    palette_finishes: Optional[Dict[str, str]] = None,
    style_profile: str = "classic",
) -> Dict[str, int]:
    """Verify compiled SVG layer masks have zero 3D Z-collisions, LED leaks, <3mm micro-dots, or framed interior pads."""
    out = {
        "post_svg_z_collision_px": 0,
        "led_window_leak_px": 0,
        "post_svg_micro_dots": 0,
        "framed_interior_pads": 0,
    }
    if not svg_masks or not placements or len(svg_masks) != len(placements):
        return out
    if not any("bonding" in p for p in placements[1:]):
        return out

    try:
        fin_map = normalize_palette_finishes(palette_finishes) or {}
    except ValueError:
        fin_map = {}
    uses_sub_stack = bool(
        str(style_profile or "classic").strip().lower() == "contour_relief"
        or (sub_stack_bondings is not None and any(bool(b) for b in sub_stack_bondings))
        or (
            layer_meta is not None
            and any(
                isinstance(m, dict) and (m.get("sub_stack_bonding") is not None or m.get("depth_zone_id") is not None)
                for m in layer_meta
            )
        )
        or any(isinstance(p, dict) and p.get("sub_stack_bonding") is not None for p in placements)
    )

    def _layer_paper_thickness(idx: int, pl_obj: Dict[str, Any]) -> float:
        m_obj = layer_meta[idx] if (layer_meta and 0 <= idx < len(layer_meta) and isinstance(layer_meta[idx], dict)) else {}
        raw_t = m_obj.get("layer_thickness_mm") if m_obj.get("layer_thickness_mm") is not None else pl_obj.get("layer_thickness_mm")
        if raw_t is not None and float(raw_t) > 0.0:
            return float(raw_t)
        fin_v = str(m_obj.get("paper_finish") or pl_obj.get("paper_finish") or "")
        if not fin_v and colors and 0 <= idx < len(colors):
            try:
                fin_v = fin_map.get(normalize_hex_color(colors[idx]), "matte")
            except ValueError:
                fin_v = "matte"
        return 0.34 if str(fin_v).strip().lower() == "glitter" else float(DEFAULT_FLUSH_SHEET_THICKNESS_MM)

    H_s, W_s = svg_masks[0].shape
    m0 = svg_masks[0] > 0
    t0 = _layer_paper_thickness(0, placements[0] if isinstance(placements[0], dict) else {})
    layer_z: List[float] = [t0]
    z_ceiling = np.where(m0, t0, 0.0).astype(np.float32)
    min_coll_px = max(4, int(round(1.5 * float(ppm) * float(ppm))))
    z_coll_px = 0
    led_leak_px = 0
    micro_dots = 0
    framed_int_pads = 0

    led_win_mask: Optional[np.ndarray] = None
    if is_led and len(svg_masks) >= 2:
        top_m = svg_masks[-1] > 0
        inset_5 = max(1, int(round(5.0 * float(ppm))))
        inner_5 = np.zeros((H_s, W_s), dtype=bool)
        if H_s > 2 * inset_5 and W_s > 2 * inset_5:
            inner_5[inset_5:H_s - inset_5, inset_5:W_s - inset_5] = True
        raw_win = (~top_m) if (~top_m).any() else inner_5
        # Erode 1px so 4.0-vs-5.0 ppm raster rounding on the frame lip never triggers a spurious 1px edge hit
        led_win_mask = cv2.erode(raw_win.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1) > 0

    centered_foam_heroes_used = 0
    for i in range(1, len(svg_masks)):
        m_i = svg_masks[i] > 0
        pl = placements[i]
        bond = str(pl.get("bonding", "FOAM_TAPE"))
        host = pl.get("mount_host_layer")
        host_idx = int(host) if (host is not None and 0 <= int(host) < i) else (i - 1)
        z_host = float(layer_z[host_idx])

        dots_i = pl.get("dots", [])
        if dots_i and float(pl.get("dot_d_mm", 1.6) or 1.6) < 3.0 - 1e-6:
            micro_dots += len(dots_i)
            if issues_out is not None:
                issues_out.append(f"L{i:02d}:micro_dots={len(dots_i)}(d={pl.get('dot_d_mm')})")

        pads_i = pl.get("pads", [])
        strips_i = pl.get("strips", [])
        pad_d_i = float(pl.get("pad_d_mm", 0.0) or 0.0)
        if pads_i and pad_d_i <= 0.0:
            pad_d_i = min(
                min(float(pd.get("width_mm", 4.0)), float(pd.get("len_mm", 4.0)))
                for pd in pads_i
            )
        strip_w_i = float(pl.get("min_pad_mm", 0.0) or 0.0)
        if strips_i and strip_w_i <= 0.0:
            strip_w_i = min(
                min(float(st.get("width_mm", 3.0)), float(st.get("len_mm", 3.0)))
                for st in strips_i
            )
        has_centered_foam = bool(
            (len(pads_i) >= 1 or len(strips_i) >= 1)
            and (len(pads_i) == 0 or pad_d_i >= 3.5 - 1e-6)
            and (len(strips_i) == 0 or strip_w_i >= 2.5 - 1e-6)
        )
        is_valid_centered_hero = bool(
            (not is_led)
            and bool(pl.get("is_centered_foam_hero"))
            and bond == "FOAM_TAPE"
            and len(dots_i) == 0
            and has_centered_foam
            and centered_foam_heroes_used < 3
        )
        if is_valid_centered_hero:
            centered_foam_heroes_used += 1
        elif has_frame and bond == "FOAM_TAPE":
            n_pads_i = (
                len(pads_i)
                + len(dots_i)
                + sum(1 for st in strips_i if str(st.get("side", "")) == "Pad")
                + (
                    sum(1 for st in strips_i if str(st.get("side", "")) == "Center")
                    if bool(pl.get("is_centered_foam_hero"))
                    else 0
                )
            )
            if n_pads_i > 0:
                framed_int_pads += n_pads_i
                if issues_out is not None:
                    issues_out.append(
                        f"L{i:02d}:framed_interior_pads={n_pads_i}"
                        f"(cfh={bool(pl.get('is_centered_foam_hero'))},pad_d={pad_d_i:.1f},min_w={strip_w_i:.1f},used={centered_foam_heroes_used})"
                    )

        meta_i = layer_meta[i] if (layer_meta and 0 <= i < len(layer_meta) and isinstance(layer_meta[i], dict)) else {}
        t_paper_i = _layer_paper_thickness(i, pl)
        ssb_i = _resolve_sub_stack_bonding(i, pl, sub_stack_bondings, layer_meta)
        explicit_sp = (
            meta_i.get("spacer_mm")
            if meta_i.get("spacer_mm") is not None
            else (pl.get("spacer_mm") if pl.get("spacer_mm") is not None else pl.get("foam_mm"))
        )
        if bond == "FOAM_TAPE":
            sp = max(1, int(pl.get("spacer_layers", 1) or 1))
            if ssb_i == "ADHESIVE_SHEET":
                t_sp_i = float(explicit_sp) if explicit_sp is not None else float(DEFAULT_ADHESIVE_SHEET_THICKNESS_MM)
            else:
                eff_foam_mm = float(zone_foam_mm) if uses_sub_stack else 0.80
                t_sp_i = float(explicit_sp) if explicit_sp is not None else (eff_foam_mm * sp)
            z_bottom_i = z_host + t_sp_i
            z_top_i = z_bottom_i + t_paper_i
            raw_coll = m_i & (z_ceiling > (z_bottom_i + 0.12))
            if int(raw_coll.sum()) >= min_coll_px:
                n_cc, _, st, _ = cv2.connectedComponentsWithStats(raw_coll.astype(np.uint8), connectivity=8)
                layer_coll = 0
                for cid in range(1, n_cc):
                    if int(st[cid, cv2.CC_STAT_AREA]) >= min_coll_px:
                        layer_coll += int(st[cid, cv2.CC_STAT_AREA])
                if layer_coll > 0:
                    z_coll_px += layer_coll
                    if issues_out is not None:
                        issues_out.append(f"L{i:02d}:post_svg_z_collision_px={layer_coll}(host=L{host_idx:02d},sp={sp})")
            if led_win_mask is not None:
                fm_src = None
                for mk_key in ("strip_mask", "pad_mask", "dot_mask"):
                    arr_mk = pl.get(mk_key)
                    if arr_mk is not None:
                        b_mk = np.asarray(arr_mk) > 0
                        fm_src = b_mk if fm_src is None else (fm_src | b_mk)
                if fm_src is not None and fm_src.any():
                    fm_s = (
                        cv2.resize(fm_src.astype(np.uint8), (W_s, H_s), interpolation=cv2.INTER_NEAREST) > 0
                        if fm_src.shape != (H_s, W_s)
                        else fm_src
                    )
                    layer_leak = int((fm_s & led_win_mask).sum())
                    if layer_leak > 0:
                        led_leak_px += layer_leak
                        if issues_out is not None:
                            issues_out.append(f"L{i:02d}:led_window_leak_px={layer_leak}")
        elif bool(pl.get("is_multipiece_applique")) and bond == "FLAT_GLUE":
            # Each discrete flat-glued appliqué piece rests directly atop its own underlying solid layer.
            t_adh_mp = (
                (float(explicit_sp) if explicit_sp is not None else float(DEFAULT_ADHESIVE_SHEET_THICKNESS_MM))
                if ssb_i == "ADHESIVE_SHEET"
                else 0.0
            )
            z_ceiling = np.where(m_i, z_ceiling + t_adh_mp + t_paper_i, z_ceiling)
            z_top_i = float(z_ceiling[m_i].max()) if m_i.any() else (z_host + t_adh_mp + t_paper_i)
            layer_z.append(z_top_i)
            continue
        else:
            t_adh_i = (
                (float(explicit_sp) if explicit_sp is not None else float(DEFAULT_ADHESIVE_SHEET_THICKNESS_MM))
                if ssb_i == "ADHESIVE_SHEET"
                else 0.0
            )
            z_bottom_i = z_host + t_adh_i
            z_top_i = z_bottom_i + t_paper_i
            if host is not None:
                raw_coll = m_i & (z_ceiling > (z_bottom_i + 0.12))
                if int(raw_coll.sum()) >= min_coll_px:
                    n_cc, _, st, _ = cv2.connectedComponentsWithStats(raw_coll.astype(np.uint8), connectivity=8)
                    layer_coll = 0
                    for cid in range(1, n_cc):
                        if int(st[cid, cv2.CC_STAT_AREA]) >= min_coll_px:
                            layer_coll += int(st[cid, cv2.CC_STAT_AREA])
                    if layer_coll > 0:
                        z_coll_px += layer_coll
                        if issues_out is not None:
                            issues_out.append(f"L{i:02d}:post_svg_z_collision_px={layer_coll}(FLAT_GLUE,host=L{host_idx:02d})")

        z_ceiling = np.where(m_i, np.maximum(z_ceiling, z_top_i), z_ceiling)
        layer_z.append(z_top_i)

    out["post_svg_z_collision_px"] = int(z_coll_px)
    out["led_window_leak_px"] = int(led_leak_px)
    out["post_svg_micro_dots"] = int(micro_dots)
    out["framed_interior_pads"] = int(framed_int_pads)
    return out


_QA_CHECK_DIAG_KEYS: Dict[str, Tuple[str, ...]] = {
    "1_wasm_fit": ("mats", "missing_svg_layers"),
    "2_exact_scale": ("scale_err_mm",),
    "3_single_piece": ("maxP", "multipiece_applique_layers", "multipiece_invalid_foam", "multipiece_uncuttable_piece"),
    "4_svg_payload": ("svg_kb", "svg_bytes"),
    "5_blade_hardened": ("hairpins", "open_cut_subpaths"),
    "6_foam_zero_defect": (
        "foam_over_air_px",
        "edge_bleed_px",
        "non_base_flat_glue_air",
        "exposed_edge_violations",
        "min_pad_mm",
        "micro_dots",
        "post_svg_z_collision_px",
        "led_window_leak_px",
        "post_svg_micro_dots",
        "framed_interior_pads",
        "frame_downgraded_flat_glue",
        "foam_issues",
    ),
    "7_pen_attached": ("pen_oob_vertices", "duplicate_layer_ids"),
    "8_cut_time_budget": ("total_est_min", "total_est_min_raw", "blade_lifts", "mats"),
    "9_palette_swatches": (
        "check9_reference",
        "eff_gamut_de",
        "eff_focal_de",
        "eff_edge_de",
        "unique_swatches",
        "interior_unique_colors",
        "foreground_coverage_pct",
        "palette_ceilings",
        "compact_ornament_gamut_bonus_dE",
        "n_interior_layers",
        "shadowbox_banner_excluded_layers",
        "led_blank_artwork",
        "palette_locked",
        "palette_lock_violations",
        "min_intra_ramp_dE",
    ),
    "10_peel_integrity": (
        "peel_fractures",
        "ring_pinch_tears",
        "vanished_parts",
        "ghost_layers",
        "open_cut_subpaths",
        "missing_svg_layers",
        "duplicate_layers",
        "non_empty_layers",
        "ornament_eyelet_ok",
        "frame_rim_intact",
        "glitter_min_neck_mm",
        "glitter_peel_failures",
    ),
    "11_hero_object_guarantee": ("hero_audit_defects",),
    "12_typography_punctuation_integrity": ("typography_audit_defects",),
}


def count_mask_outer_and_hole_cc(
    mask: Any,
    w_mm: float,
    h_mm: float,
    min_outer_mm2: float = 0.45,
    min_hole_mm2: float = 0.50,
) -> Tuple[int, int]:
    """Measure exact (outer_cc, real_hole_cc) on a binary mask using full contour nesting depth."""
    if mask is None:
        return 0, 0
    m_arr = np.asarray(mask)
    if m_arr.ndim < 2 or m_arr.shape[0] < 2 or m_arr.shape[1] < 2:
        return 0, 0
    mh, mw = m_arr.shape[:2]
    px_area_mm2 = (float(w_mm) / float(mw)) * (float(h_mm) / float(mh))
    bin_u8 = (m_arr > 0).astype(np.uint8)
    cnts, hier = cv2.findContours(bin_u8, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    if not cnts or hier is None:
        return 0, 0
    hier_arr = hier[0]
    outer_cc = 0
    hole_cc = 0
    for idx, cnt in enumerate(cnts):
        area_mm2 = float(cv2.contourArea(cnt)) * px_area_mm2
        depth = 0
        parent = int(hier_arr[idx][3])
        while parent >= 0:
            depth += 1
            parent = int(hier_arr[parent][3])
        if depth % 2 == 0:
            if area_mm2 >= float(min_outer_mm2):
                outer_cc += 1
        else:
            if area_mm2 >= float(min_hole_mm2):
                hole_cc += 1
    return outer_cc, hole_cc


def rasterize_svg_masks_aligned(
    svg_path_or_text: Union[str, Path],
    ref_masks: Sequence[Any],
    w_mm: float,
    h_mm: float,
    ppm: float,
) -> Optional[List[np.ndarray]]:
    """Fast OpenCV physical-XOR rasterization of compiled SVG Cut layers aligned to ref_masks shapes."""
    if not ref_masks or float(w_mm) <= 0.0 or float(h_mm) <= 0.0 or float(ppm) <= 0.0:
        return None
    try:
        if isinstance(svg_path_or_text, str) and svg_path_or_text.lstrip().startswith("<"):
            svg_u8, _hexes, _ids = rasterize_svg_layers_mm(
                svg_path_or_text, float(w_mm), float(h_mm), ppm=float(ppm)
            )
            svg_layers: List[np.ndarray] = [m > 0 for m in svg_u8]
        else:
            p = Path(svg_path_or_text)
            if not p.is_file():
                return None
            svg_layers = rasterize_svg_layers_at_ppm(p, ppm=float(ppm))
    except Exception:
        return None
    if len(svg_layers) != len(ref_masks):
        return None
    aligned: List[np.ndarray] = []
    for sm, rm in zip(svg_layers, ref_masks):
        rh, rw = np.asarray(rm).shape[:2]
        sm_b = sm > 0
        if sm_b.shape[:2] != (rh, rw):
            sm_r = cv2.resize(sm_b.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        else:
            sm_r = sm_b
        aligned.append(sm_r)
    return aligned


def _dedupe_severe_defects(raw_defects: Sequence[Any]) -> List[Dict[str, Any]]:
    """Normalize and deduplicate severe defect dicts by (code, target)."""
    out: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    for item in raw_defects or ():
        if hasattr(item, "to_dict"):
            d = dict(item.to_dict())
        elif isinstance(item, dict):
            d = dict(item)
        else:
            continue
        code = str(d.get("code") or "").strip()
        target = str(d.get("target") or "").strip()
        key = (code, target.lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(d)
    return out


def merge_perceptual_severe_defects(
    qa: Dict[str, Any],
    perceptual_audit: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge VLM & deterministic perceptual severe defects into qa and force FAIL on any severe defect or fatal flaw."""
    if not isinstance(qa, dict):
        return qa
    checks = qa.setdefault("checks", {})
    existing = list(qa.get("severe_defects") or [])
    pa = perceptual_audit if isinstance(perceptual_audit, dict) else {}
    aes = ((pa.get("metrics") or {}).get("aesthetic_judge") or {}) if pa else {}

    incoming: List[Any] = list(pa.get("severe_defects") or [])
    if isinstance(aes, dict) and aes.get("severe_defects"):
        incoming.extend(aes.get("severe_defects") or [])

    fatal_flaw = bool(
        pa.get("fatal_aesthetic_flaw")
        or (isinstance(aes, dict) and aes.get("fatal_aesthetic_flaw"))
    )
    if fatal_flaw and not any(
        isinstance(d, dict) and str(d.get("category") or "") in ("vlm_recognition", "typography", "hero_object")
        for d in incoming
    ):
        reason = str(
            (aes.get("severe_reason") if isinstance(aes, dict) else "")
            or (aes.get("verdict_summary") if isinstance(aes, dict) else "")
            or "Master Aesthetic Judge flagged fatal_aesthetic_flaw."
        ).strip()
        incoming.append(
            SevereDefect(
                code="SEVERE_HERO_UNRECOGNIZABLE_VLM",
                category="vlm_recognition",
                target="aesthetic_judge",
                message=f"Master Aesthetic Judge fatal flaw: {reason}",
            ).to_dict()
        )

    merged = _dedupe_severe_defects(existing + incoming)
    qa["severe_defects"] = merged

    has_hero_severe = any(
        str(d.get("category") or "") in ("hero_object", "vlm_recognition")
        or str(d.get("code") or "").startswith("SEVERE_HERO_")
        or str(d.get("code") or "") == "SEVERE_SWATCH_DROPPED"
        for d in merged
    )
    has_typo_severe = any(
        str(d.get("category") or "") == "typography"
        or str(d.get("code") or "").startswith("SEVERE_TYPOGRAPHY_")
        or str(d.get("code") or "").startswith("SEVERE_GLYPH_")
        or str(d.get("code") or "") == "SEVERE_MISSING_GLYPH_COMPONENT"
        for d in merged
    )
    if has_hero_severe:
        checks["11_hero_object_guarantee"] = False
    if has_typo_severe:
        checks["12_typography_punctuation_integrity"] = False

    if fatal_flaw or merged:
        phys_checks = {k: v for k, v in checks.items() if not str(k).startswith(("11_", "12_"))}
        passed_cnt = sum(1 for v in phys_checks.values() if bool(v))
        total_cnt = len(phys_checks) or len(checks)
        qa["score"] = f"{passed_cnt}/{total_cnt}"
        qa["overall"] = "FAIL"
    return qa


def format_qa_failure_diagnostics(qa: Dict[str, Any]) -> str:
    """Format concise per-check diagnostic metrics for every failing check in a QA scorecard."""
    checks = qa.get("checks") or {}
    metrics = qa.get("metrics") or {}
    parts: List[str] = []
    for chk, ok in checks.items():
        if ok:
            continue
        keys = _QA_CHECK_DIAG_KEYS.get(chk, ())
        kv_bits: List[str] = []
        for mk in keys:
            if mk in metrics and metrics[mk] is not None:
                val = metrics[mk]
                if isinstance(val, list) and not val:
                    continue
                kv_bits.append(f"{mk}={val!r}")
        if kv_bits:
            parts.append(f"{chk}[{', '.join(kv_bits)}]")
        else:
            parts.append(chk)
    return "; ".join(parts)


def assert_certified_or_raise(qa: Dict[str, Any]) -> None:
    """Enforce QualityGate PASS or raise SevereQualityDefectError / ValueError (HTTP 400) / RuntimeError (HTTP 500)."""
    severe_defects = qa.get("severe_defects") or []
    if severe_defects:
        parts = []
        for d in severe_defects[:5]:
            if isinstance(d, dict):
                code = str(d.get("code") or "SEVERE_DEFECT")
                msg_d = str(d.get("message") or d.get("target") or "").strip()
                parts.append(f"[{code}] {msg_d}" if msg_d else f"[{code}]")
            else:
                parts.append(str(d))
        summary = f"Severe quality defect(s) detected ({len(severe_defects)}): " + "; ".join(parts)
        raise SevereQualityDefectError(summary, severe_defects, qa)
    if qa.get("overall") == "PASS":
        return
    failed_map = {k: v for k, v in qa.get("checks", {}).items() if not v}
    failed = list(failed_map.keys())
    metrics = qa.get("metrics", {})
    if (
        failed
        and set(failed) <= {"9_palette_swatches", "8_cut_time_budget", "10_peel_integrity", "5_blade_hardened", "4_svg_payload"}
        and metrics.get("uncraftable_high_freq_source")
    ):
        raise ValueError(UNCRAFTABLE_HIGH_FREQ_MSG)
    if failed == ["9_palette_swatches"] and metrics.get("uncraftable_monochrome_source"):
        raise ValueError(
            "Uploaded artwork is monochromatic (single cardstock color) and cannot form distinct multi-layer swatches "
            "without a mat frame. Upload multi-color artwork, enable a mat frame, or switch to LED Lightbox mode."
        )
    if (
        failed
        and set(failed) <= {"9_palette_swatches", "10_peel_integrity"}
        and metrics.get("uncraftable_subcuttable_source")
    ):
        raise ValueError(
            "Artwork focal detail is smaller than Cricut Joy Xtra's minimum cuttable cardstock feature size "
            "(25 mm²); please upload artwork with larger bold shapes."
        )
    if (
        not qa.get("checks", {}).get("9_palette_swatches", True)
        and metrics.get("led_blank_artwork")
    ):
        raise ValueError(
            "Uploaded artwork has insufficient cuttable detail for this LED lightbox size and frame."
        )
    if (
        failed == ["9_palette_swatches"]
        and metrics.get("insufficient_layer_budget")
        and metrics.get("check9_reference") != "adapted_rgb"
    ):
        raise ValueError(
            "Artwork has more distinct colors than fit faithfully in this tight layer budget after structural "
            "frame or banner layers. Increase max_layers (e.g. 8-12), remove the frame or text banner, or choose a "
            "cardstock pack theme."
        )
    diag = format_qa_failure_diagnostics(qa)
    msg = f"QA certification failed ({qa.get('score')}): {failed_map}"
    if diag:
        msg = f"{msg} | diagnostics: {diag}"
    raise RuntimeError(msg)


def _hex_delta_e76(hx_a: str, hx_b: str) -> float:
    """Compute CIELAB Delta-E76 between two '#RRGGBB' hex colors."""
    ra, ga, ba = _parse_hex_rgb(hx_a)
    rb, gb, bb = _parse_hex_rgb(hx_b)
    arr = np.array([[[ra, ga, ba], [rb, gb, bb]]], dtype=np.float32) / 255.0
    lab = cv2.cvtColor(arr, cv2.COLOR_RGB2Lab)[0]
    diff = lab[0].astype(np.float32) - lab[1].astype(np.float32)
    return float(np.sqrt(np.sum(diff * diff)))


def _resolve_sub_stack_bonding(
    idx: int,
    placement: Optional[Dict[str, Any]],
    sub_stack_bondings: Optional[Sequence[str]],
    layer_meta: Optional[Sequence[Dict[str, Any]]],
) -> Optional[str]:
    """Resolve explicit sub-stack bonding ('FLAT_GLUE' | 'ADHESIVE_SHEET' | 'FOAM_SPACER') if present."""
    cand = None
    if isinstance(placement, dict) and placement.get("sub_stack_bonding"):
        cand = str(placement.get("sub_stack_bonding"))
    elif layer_meta and 0 <= idx < len(layer_meta) and isinstance(layer_meta[idx], dict) and layer_meta[idx].get("sub_stack_bonding"):
        cand = str(layer_meta[idx].get("sub_stack_bonding"))
    elif sub_stack_bondings and 0 <= idx < len(sub_stack_bondings) and sub_stack_bondings[idx]:
        cand = str(sub_stack_bondings[idx])
    if not cand:
        return None
    up = cand.strip().upper()
    return up if up in VALID_SUB_STACK_BONDINGS else None


def _compute_total_stack_height_mm(
    eff_layers: int,
    placements: Optional[List[Dict[str, Any]]],
    sub_stack_bondings: Optional[Sequence[str]],
    layer_meta: Optional[Sequence[Dict[str, Any]]],
    colors: Optional[List[Any]],
    palette_finishes: Optional[Dict[str, str]],
    zone_foam_mm: float,
    style_profile: str,
) -> Tuple[float, bool]:
    """Compute physical Z-cavity stack height in mm and whether sub-stack / contour Z-rules apply."""
    try:
        fin_map = normalize_palette_finishes(palette_finishes) or {}
    except ValueError:
        fin_map = {}
    uses_sub_stack = bool(
        str(style_profile or "classic").strip().lower() == "contour_relief"
        or (sub_stack_bondings is not None and any(bool(b) for b in sub_stack_bondings))
        or (
            layer_meta is not None
            and any(
                isinstance(m, dict) and (m.get("sub_stack_bonding") is not None or m.get("depth_zone_id") is not None)
                for m in layer_meta
            )
        )
        or (
            placements is not None
            and any(isinstance(p, dict) and p.get("sub_stack_bonding") is not None for p in placements)
        )
    )
    z_by_layer: List[float] = []
    for i in range(max(0, int(eff_layers))):
        pl_i = placements[i] if (placements and i < len(placements) and isinstance(placements[i], dict)) else {}
        meta_i = layer_meta[i] if (layer_meta and i < len(layer_meta) and isinstance(layer_meta[i], dict)) else {}
        raw_t = meta_i.get("layer_thickness_mm") if meta_i.get("layer_thickness_mm") is not None else pl_i.get("layer_thickness_mm")
        if raw_t is not None and float(raw_t) > 0.0:
            t_paper = float(raw_t)
        else:
            fin_i = str(meta_i.get("paper_finish") or pl_i.get("paper_finish") or "")
            if not fin_i and colors and i < len(colors):
                try:
                    fin_i = fin_map.get(normalize_hex_color(colors[i]), "matte")
                except ValueError:
                    fin_i = "matte"
            t_paper = 0.34 if str(fin_i).strip().lower() == "glitter" else float(DEFAULT_FLUSH_SHEET_THICKNESS_MM)
        t_spacer = 0.0
        host_z = 0.0
        if i > 0:
            raw_host = pl_i.get("mount_host_layer")
            if isinstance(raw_host, (int, float)) and not isinstance(raw_host, bool) and 0 <= int(raw_host) < len(z_by_layer):
                host_z = z_by_layer[int(raw_host)]
            elif z_by_layer:
                host_z = z_by_layer[-1]
            ssb = _resolve_sub_stack_bonding(i, pl_i, sub_stack_bondings, layer_meta)
            bond = str(pl_i.get("bonding") or "FOAM_TAPE").strip().upper()
            explicit_sp = (
                meta_i.get("spacer_mm")
                if meta_i.get("spacer_mm") is not None
                else (pl_i.get("spacer_mm") if pl_i.get("spacer_mm") is not None else pl_i.get("foam_mm"))
            )
            if ssb == "ADHESIVE_SHEET":
                t_spacer = float(explicit_sp) if explicit_sp is not None else float(DEFAULT_ADHESIVE_SHEET_THICKNESS_MM)
            elif ssb == "FLAT_GLUE" or (ssb is None and bond == "FLAT_GLUE"):
                t_spacer = 0.0
            else:
                n_sp = max(1, int(pl_i.get("spacer_layers", 1) or 1))
                eff_zf = float(pl_i.get("zone_foam_mm")) if pl_i.get("zone_foam_mm") is not None else float(zone_foam_mm)
                default_foam = eff_zf if uses_sub_stack else 1.5
                t_spacer = float(explicit_sp) if explicit_sp is not None else (float(n_sp) * default_foam)
        z_by_layer.append(host_z + max(0.0, t_paper) + max(0.0, t_spacer))
    total_mm = max(z_by_layer) if z_by_layer else 0.0
    return round(total_mm, 3), uses_sub_stack


def certify(
    svg_path: Path,
    placements: List[Dict[str, Any]],
    maxP: int,
    target_w_mm: float,
    target_h_mm: float,
    layers: Optional[int],
    expect_pen: int,
    wasm_audit_fn: Optional[WasmAuditFn] = None,
    masks: Optional[List[Any]] = None,
    pen_draw_paths: Optional[List[Dict[str, Any]]] = None,
    ppm: float = 5.0,
    pinned_tail: int = 0,
    wasm_row: Optional[Dict[str, Any]] = None,
    colors: Optional[List[Any]] = None,
    is_led: bool = False,
    min_neck_mm: float = 1.0,
    source_rgb: Optional[Any] = None,
    adapted_rgb: Optional[Any] = None,
    pad_px: int = 0,
    allow_color_shift: bool = False,
    frame_tail: Optional[int] = None,
    mode: str = "",
    max_layers: Optional[int] = None,
    allow_multipiece_applique: bool = False,
    multipiece_layer_indices: Optional[List[int]] = None,
    run_virtual_vm: bool = False,
    custom_text: Optional[str] = None,
    banner_layers: Optional[Union[int, Sequence[int]]] = None,
    adaptation_plan: Optional[Dict[str, Any]] = None,
    focal_heroes: Optional[List[Dict[str, Any]]] = None,
    text_layer_idx: Optional[int] = None,
    text_style: Optional[str] = None,
    expected_text_apertures: Optional[int] = None,
    expected_text_holes: Optional[int] = None,
    palette_locked: bool = False,
    palette_finishes: Optional[Dict[str, str]] = None,
    custom_palette: Optional[Sequence[str]] = None,
    style_profile: str = "classic",
    font_style: str = "auto",
    lettering_mode: str = "stencil_cutout",
    zone_foam_mm: float = DEFAULT_ZONE_FOAM_MM,
    sub_stack_bondings: Optional[Sequence[str]] = None,
    layer_meta: Optional[Sequence[Dict[str, Any]]] = None,
    layer_metadata: Optional[Sequence[Dict[str, Any]]] = None,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
    budget_compressed: bool = False,
) -> Dict[str, Any]:
    """Run CriCanvas.wasm layout fit + physical QA certification (including Gates 11 & 12) on a compiled SVG."""
    eff_layer_meta = layer_metadata if layer_metadata is not None else layer_meta
    svg_p = Path(svg_path)
    if wasm_row is None:
        if wasm_audit_fn is not None:
            wasm_row = wasm_audit_fn(str(svg_p), int(expect_pen), float(target_w_mm), float(target_h_mm))
        else:
            wasm_row = {
                "id": "unverified",
                "layers": layers if layers is not None else (len(masks) if masks else 1),
                "mats": layers if layers is not None else (len(masks) if masks else 1),
                "pen": expect_pen,
                "scale_err_mm": 999.0,
                "svg_kb": round(svg_p.stat().st_size / 1024.0, 1) if svg_p.is_file() else 0.0,
                "pass": False,
                "error": "wasm_audit_fn is required for certification",
            }

    eff_layers = int(layers if layers is not None else (len(masks) if masks else wasm_row.get("layers", 1)))
    # Single peel-integrity pass via return_masks=True inside evaluate_10point_qa_gate
    qa = evaluate_10point_qa_gate(
        str(svg_p),
        wasm_row,
        placements,
        int(maxP),
        float(target_w_mm),
        float(target_h_mm),
        layers=eff_layers,
        expect_pen=int(expect_pen),
        min_neck_mm=float(min_neck_mm),
        return_masks=True,
    )
    peel_report = qa.get("peel_report", {})
    per_layer = peel_report.get("layers_detail", [])
    qa["metrics"]["ring_pinch_tears"] = int(
        peel_report.get("total_ring_pinch_tears", qa["metrics"].get("ring_pinch_tears", 0))
    )
    open_cut_subpaths = int(peel_report.get("open_cut_subpaths", 0))
    qa["metrics"]["open_cut_subpaths"] = open_cut_subpaths
    if open_cut_subpaths > 0:
        qa["checks"]["5_blade_hardened"] = False
        qa["checks"]["10_peel_integrity"] = False
    missing_svg_layers = abs(eff_layers - len(per_layer)) if eff_layers > 0 else 0
    qa["metrics"]["missing_svg_layers"] = int(missing_svg_layers)
    if eff_layers > 0:
        if len(per_layer) != eff_layers:
            qa["checks"]["10_peel_integrity"] = False
        if int(wasm_row.get("layers", 0)) != eff_layers:
            qa["checks"]["1_wasm_fit"] = False
            qa["checks"]["10_peel_integrity"] = False

    check_end = (
        len(per_layer) - 1
        if (pinned_tail > 0 and len(per_layer) > 1 and (eff_layers <= 0 or len(per_layer) == eff_layers))
        else len(per_layer)
    )
    clean_custom_text = " ".join(str(custom_text or "").strip().split())
    explicit_banner_idx_set: set[int] = set()
    if text_layer_idx is not None:
        explicit_banner_idx_set.add(int(text_layer_idx))
    if isinstance(banner_layers, (list, tuple, set)):
        for bl_i in banner_layers:
            explicit_banner_idx_set.add(int(bl_i))

    verified_mp_set = set()
    mp_invalid_foam = False
    mp_uncuttable_piece = False
    if allow_multipiece_applique and multipiece_layer_indices:
        placement_by_idx = {int(p.get("layer_idx", i)): p for i, p in enumerate(placements or [])}
        for raw_idx in multipiece_layer_indices:
            idx = int(raw_idx)
            if not (0 <= idx < check_end):
                continue
            p_info = placement_by_idx.get(idx, {})
            if str(p_info.get("bonding", "")).upper() != "FLAT_GLUE":
                # Zero floating foam-tape islands allowed — multi-piece appliqués MUST be FLAT_GLUE!
                mp_invalid_foam = True
                continue
            verified_mp_set.add(idx)
            pl_id_str = str(
                (per_layer[idx].get("id") or per_layer[idx].get("layer_id") or "")
                if idx < len(per_layer)
                else ""
            )
            is_text_or_stencil_mp = bool(
                idx in explicit_banner_idx_set
                or _has_banner_metadata(p_info)
                or (pl_id_str and _TEXT_STENCIL_LAYER_ID_RE.search(pl_id_str))
                or (
                    masks
                    and idx >= 2
                    and idx < len(masks)
                    and _is_welded_shadowbox_plaque_pair(
                        masks[idx - 1],
                        masks[idx],
                        pad_px=int(pad_px),
                        ppm=float(ppm),
                        text_pl=p_info,
                        explicit_text=bool(clean_custom_text),
                    )
                )
            )
            # Enforce minimum cuttability on every decorative appliqué piece (area >= 6.0 mm^2 and width >= 1.8 mm).
            # Exempt text/stencil layers (punctuation dot apertures >= 1.50 mm^2 / letter counters >= 1.15 mm^2)
            # so crisp '!' dots and letter counters never falsely fail decorative scrap floors!
            if masks and idx < len(masks) and float(ppm) > 0:
                m_u8 = (masks[idx] > 0).astype(np.uint8)
                n_cc, lab_m, st_m, _ = cv2.connectedComponentsWithStats(m_u8, connectivity=8)
                if n_cc <= 1:
                    mp_uncuttable_piece = True
                else:
                    min_area_mm2 = (
                        min(float(TYPOGRAPHY_MIN_COUNTER_AREA_MM2), float(PUNCTUATION_MIN_DOT_AREA_MM2), float(STENCIL_MIN_DOT_APERTURE_AREA_MM2))
                        if is_text_or_stencil_mp
                        else 6.0
                    )
                    min_width_mm = float(TYPOGRAPHY_MIN_COUNTER_WIDTH_MM) if is_text_or_stencil_mp else 1.8
                    for c_i in range(1, n_cc):
                        area_mm2 = float(st_m[c_i, cv2.CC_STAT_AREA]) / (float(ppm) ** 2)
                        if area_mm2 < min_area_mm2:
                            mp_uncuttable_piece = True
                            break
                        dt_max = float(cv2.distanceTransform((lab_m == c_i).astype(np.uint8), cv2.DIST_L2, 5).max())
                        if (2.0 * dt_max / float(ppm)) < min_width_mm:
                            mp_uncuttable_piece = True
                            break

    svg_max_cc = max(
        (int(per_layer[i].get("n_before", 1)) for i in range(check_end) if i not in verified_mp_set),
        default=1,
    )
    eff_max_p = max(int(maxP), svg_max_cc)
    qa["metrics"]["maxP"] = eff_max_p
    qa["metrics"]["multipiece_applique_layers"] = sorted(verified_mp_set)
    qa["metrics"]["multipiece_invalid_foam"] = bool(mp_invalid_foam)
    qa["metrics"]["multipiece_uncuttable_piece"] = bool(mp_uncuttable_piece)
    if eff_max_p > 1 or mp_invalid_foam or mp_uncuttable_piece:
        qa["checks"]["3_single_piece"] = False
    elif verified_mp_set and int(maxP) <= 1 and svg_max_cc <= 1:
        # evaluate_10point_qa_gate already checked maxP <= 1; ensure Check 3 passes cleanly for verified FLAT_GLUE appliqués
        qa["checks"]["3_single_piece"] = True

    qa["metrics"]["scale_err_mm"] = round(float(wasm_row.get("scale_err_mm", 0.0) or 0.0), 4)
    svg_cut_groups, svg_masks_4, dup_layer_ids = _inspect_svg_layers_at_ppm(svg_p, ppm=4.0)
    foam_issues: List[str] = []
    for p_idx, pl in enumerate(placements or []):
        li = int(pl.get("layer_idx", p_idx))
        if int(pl.get("foam_over_air_px", 0)) > 0:
            foam_issues.append(
                f"L{li:02d}:foam_over_air_px={int(pl['foam_over_air_px'])}({pl.get('bonding')},host={pl.get('mount_host_layer')})"
            )
        if int(pl.get("edge_bleed_px", 0)) > 0:
            foam_issues.append(f"L{li:02d}:edge_bleed_px={int(pl['edge_bleed_px'])}")
        if int(pl.get("exposed_edge_violations", 0)) > 0:
            foam_issues.append(f"L{li:02d}:exposed_edge_violations={int(pl['exposed_edge_violations'])}")
        if int(pl.get("footprint_pieces", pl.get("total_pieces", 0))) > 25:
            foam_issues.append(f"L{li:02d}:footprint_pieces={int(pl.get('footprint_pieces', pl.get('total_pieces', 0)))}>25")
    eff_zone_foam_mm = float(zone_foam_mm if zone_foam_mm is not None else DEFAULT_ZONE_FOAM_MM)
    norm_style_profile = str(style_profile or "classic").strip().lower() or "classic"
    post_svg_foam = _audit_post_svg_foam_physics(
        svg_masks_4,
        placements,
        is_led=is_led,
        ppm=4.0,
        has_frame=bool(frame_tail is not None and int(frame_tail) > 0),
        issues_out=foam_issues,
        zone_foam_mm=eff_zone_foam_mm,
        sub_stack_bondings=sub_stack_bondings,
        layer_meta=eff_layer_meta,
        colors=colors,
        palette_finishes=palette_finishes,
        style_profile=norm_style_profile,
    )
    frame_downgraded_flat_glue = 0
    if frame_tail is not None and int(frame_tail) > 0 and placements:
        f_end_q = len(placements)
        f_start_q = max(1, f_end_q - int(frame_tail))
        for fi_q in range(f_start_q, f_end_q):
            pl_f = placements[fi_q]
            if isinstance(pl_f, dict) and "bonding" in pl_f and str(pl_f.get("bonding") or "").upper() != "FOAM_TAPE":
                ssb_f = _resolve_sub_stack_bonding(fi_q, pl_f, sub_stack_bondings, eff_layer_meta)
                is_intentional_flush = bool(
                    ssb_f in ("FLAT_GLUE", "ADHESIVE_SHEET")
                    or (
                        norm_style_profile == "contour_relief"
                        and ssb_f != "FOAM_SPACER"
                        and int(pl_f.get("foam_over_air_px", 0)) == 0
                        and int(pl_f.get("exposed_edge_violations", 0)) == 0
                        and not pl_f.get("downgraded_overhang")
                    )
                )
                if is_intentional_flush:
                    continue
                frame_downgraded_flat_glue += 1
                li_f = int(pl_f.get("layer_idx", fi_q))
                foam_issues.append(
                    f"L{li_f:02d}:frame_downgraded_to_{pl_f.get('bonding')}(host={pl_f.get('mount_host_layer')})"
                )
    total_stack_h_mm, stack_z_enforced = _compute_total_stack_height_mm(
        eff_layers,
        placements,
        sub_stack_bondings,
        eff_layer_meta,
        colors,
        palette_finishes,
        eff_zone_foam_mm,
        norm_style_profile,
    )
    qa["metrics"].update(post_svg_foam)
    qa["metrics"]["frame_downgraded_flat_glue"] = int(frame_downgraded_flat_glue)
    qa["metrics"]["total_stack_height_mm"] = float(total_stack_h_mm)
    qa["metrics"]["max_stack_height_mm"] = float(MAX_STACK_HEIGHT_MM)
    qa["metrics"]["style_profile"] = norm_style_profile
    if stack_z_enforced and total_stack_h_mm > float(MAX_STACK_HEIGHT_MM) + 1e-6:
        foam_issues.append(
            f"total_stack_height_mm={total_stack_h_mm:.2f}>{float(MAX_STACK_HEIGHT_MM):.2f}"
        )
    qa["metrics"]["foam_issues"] = foam_issues
    if (
        post_svg_foam["post_svg_z_collision_px"] > 0
        or post_svg_foam["led_window_leak_px"] > 0
        or post_svg_foam["post_svg_micro_dots"] > 0
        or post_svg_foam["framed_interior_pads"] > 0
        or frame_downgraded_flat_glue > 0
        or (stack_z_enforced and total_stack_h_mm > float(MAX_STACK_HEIGHT_MM) + 1e-6)
    ):
        qa["checks"]["6_foam_zero_defect"] = False
    svg_pen_oob = _check_svg_pen_host_containment(svg_p, ppm=float(ppm) if ppm > 0 else 5.0)
    pen_oob = _check_pen_host_containment(masks, pen_draw_paths, ppm) + svg_pen_oob
    qa["metrics"]["pen_oob_vertices"] = pen_oob
    qa["metrics"]["duplicate_layer_ids"] = dup_layer_ids
    if pen_oob > 0 or dup_layer_ids:
        qa["checks"]["7_pen_attached"] = False

    dup_layers = max(
        _count_duplicate_adjacent_layers(masks, layer_metadata=eff_layer_meta),
        _count_duplicate_adjacent_layers(svg_masks_4, layer_metadata=eff_layer_meta),
    )
    qa["metrics"]["duplicate_layers"] = dup_layers
    if dup_layers > 0:
        qa["checks"]["10_peel_integrity"] = False

    if str(mode).strip().lower() == "diecut_ornament":
        eyelet_ok = _check_svg_ornament_eyelet(svg_cut_groups)
        qa["metrics"]["ornament_eyelet_ok"] = bool(eyelet_ok)
        if not eyelet_ok:
            qa["checks"]["10_peel_integrity"] = False

    if frame_tail is not None and int(frame_tail) > 0:
        rim_ok = _check_svg_frame_rim_intact(svg_masks_4, frame_tail=int(frame_tail), pinned_tail=int(pinned_tail), ppm=4.0)
        qa["metrics"]["frame_rim_intact"] = bool(rim_ok)
        if not rim_ok:
            qa["checks"]["10_peel_integrity"] = False

    eff_masks = masks if masks else (svg_masks_4 if svg_masks_4 else None)
    eff_ppm = (
        float(ppm)
        if (masks and float(ppm) > 0)
        else (4.0 if ((not masks) and svg_masks_4) else (float(ppm) if float(ppm) > 0 else 5.0))
    )
    eff_pad_px = (
        int(pad_px)
        if masks
        else (int(round(float(pad_px) * 4.0 / float(ppm))) if (pad_px > 0 and float(ppm) > 0) else 0)
    )
    check9_ref_rgb = adapted_rgb if adapted_rgb is not None else source_rgb
    sanity, n_interior = _compute_visual_sanity(
        eff_masks,
        colors,
        source_rgb=check9_ref_rgb,
        pad_px=eff_pad_px,
        allow_color_shift=allow_color_shift,
        is_led=is_led,
        pinned_tail=pinned_tail,
        frame_tail=frame_tail,
        ppm=eff_ppm,
        mode=mode,
        placements=placements,
        custom_text=custom_text,
        banner_layers=banner_layers,
    )
    qa["metrics"].update(sanity)
    qa["metrics"]["check9_reference"] = "adapted_rgb" if adapted_rgb is not None else "source_rgb"
    qa["metrics"]["n_interior_layers"] = n_interior
    qa["metrics"]["max_layers_budget"] = int(max_layers) if max_layers is not None else None
    qa["metrics"]["uncraftable_high_freq_source"] = False
    qa["metrics"]["uncraftable_monochrome_source"] = False
    qa["metrics"]["uncraftable_subcuttable_source"] = False
    qa["metrics"]["insufficient_layer_budget"] = False
    if masks:
        if sanity["non_empty_layers"] < len(masks):
            qa["checks"]["10_peel_integrity"] = False
        if len(masks) >= 2 and sanity["foreground_coverage_pct"] < 1.0:
            qa["checks"]["10_peel_integrity"] = False
    base_palette_ok = bool(qa["checks"].get("9_palette_swatches", True))
    if is_led and bool(sanity.get("led_blank_artwork", False)):
        qa["checks"]["9_palette_swatches"] = False
    monochrome_swatch_fail = bool(
        colors and (not is_led) and (len(colors) >= 3 or source_rgb is not None) and sanity["unique_swatches"] < 2
    )
    if monochrome_swatch_fail:
        qa["checks"]["9_palette_swatches"] = False
    # Contour-relief intra-ramp Delta-E gate (>= RAMP_INTRA_MIN_DE = 4.5 across adjacent layers sharing ramp_group)
    min_intra_ramp_de: Optional[float] = None
    ramp_groups_list: List[Optional[str]] = []
    for li_r in range(eff_layers):
        rg_val = None
        if layer_meta and li_r < len(layer_meta) and isinstance(layer_meta[li_r], dict):
            rg_val = layer_meta[li_r].get("ramp_group")
        if rg_val is None and placements and li_r < len(placements) and isinstance(placements[li_r], dict):
            rg_val = placements[li_r].get("ramp_group")
        ramp_groups_list.append(str(rg_val).strip() if rg_val else None)
    if colors and len(colors) >= 2:
        for li_r in range(1, min(len(colors), len(ramp_groups_list))):
            rg_prev = ramp_groups_list[li_r - 1]
            rg_cur = ramp_groups_list[li_r]
            if rg_prev and rg_cur and rg_prev == rg_cur:
                de_r = _hex_delta_e76(_norm_color_hex(colors[li_r - 1]), _norm_color_hex(colors[li_r]))
                if min_intra_ramp_de is None or de_r < min_intra_ramp_de:
                    min_intra_ramp_de = float(de_r)
    qa["metrics"]["min_intra_ramp_dE"] = round(min_intra_ramp_de, 2) if min_intra_ramp_de is not None else None
    if (
        min_intra_ramp_de is not None
        and (not bool(palette_locked))
        and float(min_intra_ramp_de) < float(RAMP_INTRA_MIN_DE) - 1e-6
    ):
        qa["checks"]["9_palette_swatches"] = False
    gamut_de = sanity.get("source_gamut_dE")
    focal_de = sanity.get("focal_gamut_dE")
    edge_de = sanity.get("edge_gamut_dE")
    cuttable_de = sanity.get("source_cuttable_dE")
    focal_cut_de = sanity.get("focal_cuttable_dE")
    edge_cut_de = sanity.get("edge_cuttable_dE")
    self_blur_de = sanity.get("source_self_blur_dE")
    micro_tv_de = sanity.get("source_micro_tv_dE")
    axis_micro_tv_de = sanity.get("source_axis_micro_tv_dE")
    hf_edge_frac = sanity.get("high_freq_edge_frac")
    # Extreme sub-millimeter micro-patterns/noise where physical 0.65mm blade-width blurring destroys
    # source structure (real photos/illustrations stay <=11.9 self_blur_dE & <=4.6 axis_micro_tv_dE;
    # 1px/2px checkerboards, 1D micro-stripes & RGB pixel noise hit >=18 self_blur_dE & >=10 axis_micro_tv_dE / >=0.12 hf_edge_frac):
    # never allow cuttable-scale blurring or themed-pack allow_color_shift to mask an uncraftable micro-pattern!
    # Do NOT classify sharp flat-swatch adapted_rgb artwork (adapted_rgb is not None) as an "Uploaded image"
    # high-frequency noise failure — raw uploads are already screened by assert_cuttable_source_frequency.
    is_uncraftable_hf_pattern = (
        False
        if adapted_rgb is not None
        else _is_uncraftable_high_freq_metrics(
            self_blur_de, micro_tv_de, axis_micro_tv_de, hf_edge_frac
        )
    )
    is_high_freq_source = is_uncraftable_hf_pattern
    use_cuttable_floor = bool(
        (not is_uncraftable_hf_pattern)
        and self_blur_de is not None
        and float(self_blur_de) >= 12.0
    )
    eff_gamut_de = (
        min(float(gamut_de), float(cuttable_de))
        if (use_cuttable_floor and gamut_de is not None and cuttable_de is not None)
        else (float(gamut_de) if gamut_de is not None else None)
    )
    eff_focal_de = (
        min(float(focal_de), float(focal_cut_de))
        if (use_cuttable_floor and focal_de is not None and focal_cut_de is not None)
        else (float(focal_de) if focal_de is not None else None)
    )
    eff_edge_de = (
        min(float(edge_de), float(edge_cut_de))
        if (use_cuttable_floor and edge_de is not None and edge_cut_de is not None)
        else (float(edge_de) if edge_de is not None else None)
    )
    is_low_budget = n_interior is not None and n_interior <= 4
    gamut_ceiling = MAX_SOURCE_FG_DE_LOW_BUDGET if is_low_budget else MAX_SOURCE_FG_DE
    focal_ceiling = MAX_FOCAL_GAMUT_DE_LOW_BUDGET if is_low_budget else MAX_FOCAL_GAMUT_DE
    edge_ceiling = MAX_EDGE_GAMUT_DE_LOW_BUDGET if is_low_budget else MAX_EDGE_GAMUT_DE
    # Sub-cuttable (<25 mm^2) focal motif on an otherwise blank canvas: peel pruning collapses interior to <=1
    # visible color (or >98.5% solid) with tiny overall gamut_dE <= 3.0 while saliency spikes focal/edge dE!
    interior_uniq = sanity.get("interior_unique_colors")
    interior_dom = sanity.get("interior_dominant_share")
    interior_collapsed_blank = bool(
        (interior_uniq is not None and int(interior_uniq) <= 1)
        or (interior_dom is not None and float(interior_dom) > 0.985)
    )
    # Compact <=115 mm frameless multi-color adapted die-cut ornaments/cake-toppers (e.g. 4" stained-glass ornaments):
    # single-CC peel-hardening >=1.0 mm necks across 3+ rich swatches naturally simplifies symmetrical stained-glass cells
    # against adapted_rgb, while collapsed 1-2 color silhouettes (unique_swatches < 3) or severe gamut drift remain rejected.
    norm_mode = str(mode).strip().lower()
    is_frameless_compact_diecut = bool(
        norm_mode in ("diecut_ornament", "diecut_cake_topper")
        and adapted_rgb is not None
        and not (frame_tail is not None and int(frame_tail) > 0)
        and max(float(target_w_mm), float(target_h_mm)) <= COMPACT_ORNAMENT_MAX_MM
        and int(sanity.get("unique_swatches", 0)) >= 3
        and (interior_uniq is None or int(interior_uniq) >= 3)
        and float(sanity.get("foreground_coverage_pct", 0.0)) >= 15.0
        and (not interior_collapsed_blank)
        and (interior_dom is None or float(interior_dom) <= 0.90)
    )
    compact_bonus_applied = 0.0
    if is_frameless_compact_diecut:
        base_g = gamut_ceiling
        gamut_ceiling += COMPACT_ORNAMENT_GAMUT_BONUS_DE
        focal_ceiling += COMPACT_ORNAMENT_GAMUT_BONUS_DE
        edge_ceiling += COMPACT_ORNAMENT_GAMUT_BONUS_DE
        if not allow_multipiece_applique:
            gamut_ceiling = max(gamut_ceiling, COMPACT_SINGLE_PIECE_GAMUT_CEILING)
            focal_ceiling = max(focal_ceiling, COMPACT_SINGLE_PIECE_FOCAL_CEILING)
            edge_ceiling = max(edge_ceiling, COMPACT_SINGLE_PIECE_EDGE_CEILING)
        compact_bonus_applied = round(gamut_ceiling - base_g, 2)
    qa["metrics"]["compact_ornament_gamut_bonus_dE"] = compact_bonus_applied
    qa["metrics"]["eff_gamut_de"] = round(eff_gamut_de, 2) if eff_gamut_de is not None else None
    qa["metrics"]["eff_focal_de"] = round(eff_focal_de, 2) if eff_focal_de is not None else None
    qa["metrics"]["eff_edge_de"] = round(eff_edge_de, 2) if eff_edge_de is not None else None
    qa["metrics"]["palette_ceilings"] = {
        "gamut": round(float(gamut_ceiling), 2),
        "focal": round(float(focal_ceiling), 2),
        "edge": round(float(edge_ceiling), 2),
    }
    gamut_fail = False
    if is_uncraftable_hf_pattern:
        qa["checks"]["9_palette_swatches"] = False
        gamut_fail = True
    if eff_gamut_de is not None and eff_gamut_de > gamut_ceiling:
        qa["checks"]["9_palette_swatches"] = False
        gamut_fail = True
    if eff_focal_de is not None and eff_focal_de > focal_ceiling:
        qa["checks"]["9_palette_swatches"] = False
        gamut_fail = True
    if eff_edge_de is not None and eff_edge_de > edge_ceiling:
        qa["checks"]["9_palette_swatches"] = False
        gamut_fail = True
    if (
        (not qa["checks"].get("9_palette_swatches", True))
        or (not qa["checks"].get("8_cut_time_budget", True))
    ) and is_high_freq_source:
        qa["metrics"]["uncraftable_high_freq_source"] = True
    if (
        gamut_fail
        and (not is_uncraftable_hf_pattern)
        and (not is_led)
        and base_palette_ok
        and interior_collapsed_blank
        and eff_gamut_de is not None
        and float(eff_gamut_de) <= 3.0
        and (
            (eff_focal_de is not None and float(eff_focal_de) > focal_ceiling)
            or (eff_edge_de is not None and float(eff_edge_de) > edge_ceiling)
        )
    ):
        qa["metrics"]["uncraftable_subcuttable_source"] = True
    allow_mono_with_subcuttable = bool(
        int(sanity.get("unique_swatches", 0)) <= 1
        and gamut_de is not None
        and float(gamut_de) <= 3.0
        and (not is_uncraftable_hf_pattern)
    )
    if (
        monochrome_swatch_fail
        and base_palette_ok
        and ((not gamut_fail) or allow_mono_with_subcuttable)
        and int(sanity.get("non_empty_layers", 0)) >= 1
        and (gamut_de is None or float(gamut_de) <= MAX_SOURCE_FG_DE)
    ):
        qa["metrics"]["uncraftable_monochrome_source"] = True
    effective_low_budget = bool(is_low_budget or (max_layers is not None and int(max_layers) <= 6))
    if (
        gamut_fail
        and (adapted_rgb is None)
        and (not is_uncraftable_hf_pattern)
        and (not is_led)
        and base_palette_ok
        and (not monochrome_swatch_fail)
        and (not qa["metrics"].get("uncraftable_subcuttable_source"))
        and effective_low_budget
        and (not interior_collapsed_blank)
        and int(sanity.get("unique_swatches", 0)) >= 2
    ):
        qa["metrics"]["insufficient_layer_budget"] = True
    svg_text = svg_p.read_text(encoding="utf-8") if svg_p.is_file() else ""
    if svg_p.is_file():
        ds_import_report = validate_svg_design_space_import(
            svg_p,
            palette_locked=bool(palette_locked),
            require_cricut_attrs=None,
        )
        qa["metrics"]["design_space_import"] = ds_import_report
        if not ds_import_report.get("ok", True):
            qa["checks"]["4_svg_payload"] = False
    else:
        qa["metrics"]["design_space_import"] = None
    severe_defects: List[Dict[str, Any]] = []
    svg_layer_fills = _extract_svg_cut_layer_fills(svg_p) if svg_p.is_file() else []

    # Strict locked-palette ownership verification across 100% of compiled SVG cut-layer fills
    qa["metrics"]["palette_locked"] = bool(palette_locked)
    qa["metrics"]["palette_lock_violations"] = []
    if bool(palette_locked):
        ref_palette_raw = custom_palette if custom_palette is not None else colors
        try:
            allowed_pal = normalize_custom_palette(ref_palette_raw) or []
        except ValueError:
            allowed_pal = []
        allowed_set = set(allowed_pal)
        lock_violations: List[Dict[str, Any]] = []
        if svg_layer_fills:
            for l_idx, gid, fills in svg_layer_fills:
                for hx in fills:
                    if hx not in allowed_set:
                        lock_violations.append({"layer_idx": int(l_idx), "layer_id": gid, "fill_hex": hx})
                if not fills and colors and l_idx < len(colors):
                    try:
                        c_hx = normalize_hex_color(colors[l_idx])
                    except ValueError:
                        c_hx = str(colors[l_idx]).strip().upper()
                    if c_hx not in allowed_set:
                        lock_violations.append({"layer_idx": int(l_idx), "layer_id": gid, "fill_hex": c_hx})
        elif colors:
            for l_idx, c_raw in enumerate(colors):
                try:
                    c_hx = normalize_hex_color(c_raw)
                except ValueError:
                    c_hx = str(c_raw).strip().upper()
                if c_hx not in allowed_set:
                    lock_violations.append({"layer_idx": int(l_idx), "layer_id": f"L{l_idx:02d}", "fill_hex": c_hx})
        qa["metrics"]["palette_lock_violations"] = lock_violations
        if lock_violations:
            qa["checks"]["9_palette_swatches"] = False
            seen_viol_layers: set[int] = set()
            for v in lock_violations:
                li = int(v["layer_idx"])
                if li in seen_viol_layers:
                    continue
                seen_viol_layers.add(li)
                severe_defects.append(
                    SevereDefect(
                        code="SEVERE_PALETTE_LOCK_VIOLATION",
                        category="palette_lock",
                        target=str(v["layer_id"] or f"L{li:02d}"),
                        layer_idx=li,
                        message=(
                            f"Cut layer {v['layer_id'] or f'L{li:02d}'} uses unowned color {v['fill_hex']} "
                            f"outside locked palette {sorted(allowed_set)}."
                        ),
                    ).to_dict()
                )

    # Compute resolved text_layer_idx early so glitter & contour-matte peel checks can scope accurately
    ft_q = max(0, int(frame_tail or 0))
    eff_text_layer_idx: Optional[int] = int(text_layer_idx) if text_layer_idx is not None else None
    if eff_text_layer_idx is None:
        if isinstance(banner_layers, (list, tuple, set)) and banner_layers:
            eff_text_layer_idx = max(int(i) for i in banner_layers)
        elif pinned_tail > 0 and masks:
            eff_text_layer_idx = max(0, len(masks) - 1 - ft_q)
        else:
            sb_excl = sanity.get("shadowbox_banner_excluded_layers") or []
            if sb_excl:
                eff_text_layer_idx = max(int(i) for i in sb_excl)

    # Glitter Cardstock stricter peel-neck check (>= GLITTER_MIN_PEEL_NECK_MM = 1.35 mm)
    glitter_fragments: Dict[int, Any] = {}
    qa["metrics"]["glitter_peel_failures"] = []
    qa["metrics"]["contour_matte_peel_failures"] = []
    try:
        fin_map = normalize_palette_finishes(palette_finishes) or {}
    except ValueError:
        fin_map = {}
    glitter_hexes = {hx for hx, fin in fin_map.items() if fin == "glitter"}
    glitter_layer_indices: List[int] = []
    if glitter_hexes and svg_p.is_file():
        qa["metrics"]["glitter_min_neck_mm"] = float(GLITTER_MIN_PEEL_NECK_MM)
        if svg_layer_fills:
            for l_idx, _gid, fills in svg_layer_fills:
                if any(hx in glitter_hexes for hx in fills):
                    glitter_layer_indices.append(int(l_idx))
                elif (not fills) and colors and l_idx < len(colors):
                    try:
                        c_hx = normalize_hex_color(colors[l_idx])
                    except ValueError:
                        c_hx = ""
                    if c_hx in glitter_hexes:
                        glitter_layer_indices.append(int(l_idx))
        elif colors:
            for l_idx, c_raw in enumerate(colors):
                try:
                    c_hx = normalize_hex_color(c_raw)
                except ValueError:
                    c_hx = ""
                if c_hx in glitter_hexes:
                    glitter_layer_indices.append(int(l_idx))
        if glitter_layer_indices and float(min_neck_mm) < float(GLITTER_MIN_PEEL_NECK_MM):
            glitter_peel = audit_svg_peel_integrity(
                str(svg_p),
                min_neck_mm=float(GLITTER_MIN_PEEL_NECK_MM),
                return_masks=True,
                layer_indices=glitter_layer_indices,
            )
            g_details = glitter_peel.get("layers_detail") or []
            g_raw_frags = glitter_peel.get("failing_layer_fragments") or {}
            g_failures: List[Dict[str, Any]] = []
            for gi in glitter_layer_indices:
                if 0 <= gi < len(g_details):
                    gd = g_details[gi]
                    pf = int(gd.get("peel_fractures", 0))
                    rt = int(gd.get("ring_pinch_tears", 0))
                    vp = int(gd.get("vanished_parts", 0))
                    if pf > 0 or rt > 0 or vp > 0 or bool(gd.get("is_ghost")):
                        g_failures.append({
                            "layer_idx": gi,
                            "layer_id": str(gd.get("layer_id") or f"L{gi:02d}"),
                            "peel_fractures": pf,
                            "ring_pinch_tears": rt,
                            "vanished_parts": vp,
                            "min_neck_mm": float(GLITTER_MIN_PEEL_NECK_MM),
                        })
                        if gi in g_raw_frags:
                            glitter_fragments[gi] = g_raw_frags[gi]
            qa["metrics"]["glitter_peel_failures"] = g_failures
            if g_failures:
                qa["checks"]["10_peel_integrity"] = False
                qa["metrics"]["peel_fractures"] = max(
                    int(qa["metrics"].get("peel_fractures", 0)),
                    sum(int(f["peel_fractures"]) for f in g_failures),
                )
                qa["metrics"]["ring_pinch_tears"] = max(
                    int(qa["metrics"].get("ring_pinch_tears", 0)),
                    sum(int(f["ring_pinch_tears"]) for f in g_failures),
                )
                qa["metrics"]["vanished_parts"] = max(
                    int(qa["metrics"].get("vanished_parts", 0)),
                    sum(int(f["vanished_parts"]) for f in g_failures),
                )

    # Contour-relief matte peel-neck check (>= CONTOUR_MATTE_MIN_PEEL_NECK_MM = 1.15 mm on non-text interior sheets)
    contour_matte_fragments: Dict[int, Any] = {}
    if (
        norm_style_profile == "contour_relief"
        and float(min_neck_mm) < float(CONTOUR_MATTE_MIN_PEEL_NECK_MM)
        and svg_p.is_file()
    ):
        qa["metrics"]["contour_matte_min_neck_mm"] = float(CONTOUR_MATTE_MIN_PEEL_NECK_MM)
        glitter_set = set(glitter_layer_indices)
        c_end_est = len(per_layer) - ft_q if (ft_q > 0 and len(per_layer) > ft_q) else len(per_layer)
        norm_let_mode = str(lettering_mode or "stencil_cutout").strip().lower()
        contour_target_indices = [
            ci
            for ci in range(1, max(1, c_end_est))
            if ci not in glitter_set
            and ci not in verified_mp_set
            and not (eff_text_layer_idx is not None and ci == eff_text_layer_idx and norm_let_mode != "applique_letters")
        ]
        contour_peel = (
            audit_svg_peel_integrity(
                str(svg_p),
                min_neck_mm=float(CONTOUR_MATTE_MIN_PEEL_NECK_MM),
                return_masks=True,
                layer_indices=contour_target_indices,
            )
            if contour_target_indices
            else {"layers_detail": [], "failing_layer_fragments": {}}
        )
        c_details = contour_peel.get("layers_detail") or []
        c_raw_frags = contour_peel.get("failing_layer_fragments") or {}
        c_end = len(c_details) - ft_q if (ft_q > 0 and len(c_details) > ft_q) else len(c_details)
        c_failures: List[Dict[str, Any]] = []
        for ci in range(1, max(1, c_end)):
            if ci in glitter_set or ci in verified_mp_set:
                continue
            if eff_text_layer_idx is not None and ci == eff_text_layer_idx and norm_let_mode != "applique_letters":
                continue
            cd = c_details[ci]
            pf = int(cd.get("peel_fractures", 0))
            rt = int(cd.get("ring_pinch_tears", 0))
            vp = int(cd.get("vanished_parts", 0))
            if pf > 0 or rt > 0 or vp > 0 or bool(cd.get("is_ghost")):
                c_failures.append({
                    "layer_idx": ci,
                    "layer_id": str(cd.get("layer_id") or f"L{ci:02d}"),
                    "peel_fractures": pf,
                    "ring_pinch_tears": rt,
                    "vanished_parts": vp,
                    "min_neck_mm": float(CONTOUR_MATTE_MIN_PEEL_NECK_MM),
                })
                if ci in c_raw_frags:
                    contour_matte_fragments[ci] = c_raw_frags[ci]
        qa["metrics"]["contour_matte_peel_failures"] = c_failures
        if c_failures:
            qa["checks"]["10_peel_integrity"] = False
            qa["metrics"]["peel_fractures"] = max(
                int(qa["metrics"].get("peel_fractures", 0)),
                sum(int(f["peel_fractures"]) for f in c_failures),
            )
            qa["metrics"]["ring_pinch_tears"] = max(
                int(qa["metrics"].get("ring_pinch_tears", 0)),
                sum(int(f["ring_pinch_tears"]) for f in c_failures),
            )
            qa["metrics"]["vanished_parts"] = max(
                int(qa["metrics"].get("vanished_parts", 0)),
                sum(int(f["vanished_parts"]) for f in c_failures),
            )

    # Gate 11: Deterministic Hero Object Guarantee directly on compiled SVG truth
    has_hero_inputs = bool(
        svg_text
        and (adaptation_plan is not None or focal_heroes is not None)
        and (
            adapted_rgb is not None
            or (
                isinstance(focal_heroes, list)
                and any(isinstance(h, dict) and h.get("mask") is not None for h in focal_heroes)
            )
        )
    )
    if has_hero_inputs:
        hero_mode = str(mode or "").strip() or ("led_lightbox" if is_led else "shadowbox_framed")
        hero_kw = _filter_kwargs(
            audit_hero_object_guarantee,
            {
                "layer_metadata": eff_layer_meta,
                "object_assemblies": object_assemblies,
            },
        )
        hero_res = audit_hero_object_guarantee(
            svg_text,
            float(target_w_mm),
            float(target_h_mm),
            adapted_rgb,
            adaptation_plan,
            focal_heroes=focal_heroes,
            mode=hero_mode,
            raw_masks=masks,
            budget_compressed=bool(budget_compressed),
            **hero_kw,
        )
        qa["hero_audit"] = hero_res
        qa["checks"]["11_hero_object_guarantee"] = bool(hero_res.get("passed", True))
        hero_sdefs = list(hero_res.get("severe_defects") or [])
        qa["metrics"]["hero_audit_defects"] = [str(d.get("code") or "") for d in hero_sdefs if isinstance(d, dict)]
        severe_defects.extend(hero_sdefs)

    # Gate 12: Zero-tolerance Typography & Punctuation SVG Integrity (both die-cut banners & shadowbox greeting plaques,
    # supporting single-piece stencil_cutout plaques, expressive font styles, and applique_letters / loose_letters plaques).
    if clean_custom_text and svg_text:
        exp_mask_holes = (
            int(expected_text_apertures)
            if expected_text_apertures is not None
            else (int(expected_text_holes) if expected_text_holes is not None else None)
        )
        typo_res = audit_typography_punctuation_integrity(
            clean_custom_text,
            masks or [],
            svg_text,
            float(target_w_mm),
            float(target_h_mm),
            text_layer_idx=eff_text_layer_idx,
            banner_uppercase=False,
            expected_mask_holes=exp_mask_holes,
            text_style=text_style,
            font_style=font_style,
            lettering_mode=lettering_mode,
        )
        if (
            not typo_res.get("passed", False)
            and clean_custom_text != clean_custom_text.upper()
            and str(mode or "").strip().lower() != "shadowbox_framed"
            and str(font_style or "auto").strip().lower() == "auto"
        ):
            typo_upper = audit_typography_punctuation_integrity(
                clean_custom_text,
                masks or [],
                svg_text,
                float(target_w_mm),
                float(target_h_mm),
                text_layer_idx=eff_text_layer_idx,
                banner_uppercase=True,
                expected_mask_holes=exp_mask_holes,
                text_style=text_style,
                font_style=font_style,
                lettering_mode=lettering_mode,
            )
            if typo_upper.get("passed", False):
                typo_res = typo_upper
        qa["typography_audit"] = typo_res
        qa["checks"]["12_typography_punctuation_integrity"] = bool(typo_res.get("passed", False))
        typo_sdefs = list(typo_res.get("severe_defects") or [])
        qa["metrics"]["typography_audit_defects"] = [str(d.get("code") or "") for d in typo_sdefs if isinstance(d, dict)]
        severe_defects.extend(typo_sdefs)
    elif pinned_tail > 0 and masks and svg_text:
        # Legacy callers omitting custom_text on die-cut banners: ZERO tolerance mask-to-SVG glyph/hole parity (no 30% fudge!)
        parsed_svg_layers = parse_svg_cut_layers_to_polygons(svg_text)
        txt_pos = max(0, len(masks) - 1 - ft_q)
        if parsed_svg_layers and len(parsed_svg_layers) == len(masks):
            top_svg = parsed_svg_layers[txt_pos]
            mask_out_cc, mask_hole_cc = count_mask_outer_and_hole_cc(
                masks[txt_pos], float(target_w_mm), float(target_h_mm)
            )
            svg_out_cc = int(top_svg.get("outer_count", 0))
            svg_hole_cc = int(top_svg.get("hole_count", 0))
            is_stencil_top = bool(mask_out_cc == 1 and mask_hole_cc >= 2)
            if is_stencil_top:
                if svg_out_cc != 1 or svg_hole_cc < mask_hole_cc:
                    qa["checks"]["10_peel_integrity"] = False
                    severe_defects.append(
                        SevereDefect(
                            code="SEVERE_TYPOGRAPHY_LOOSE_BITS" if svg_out_cc > 1 else "SEVERE_MISSING_GLYPH_COMPONENT",
                            category="typography",
                            target="banner_stencil_top_layer",
                            layer_idx=len(masks) - 1,
                            measured=float(svg_hole_cc if svg_out_cc == 1 else svg_out_cc),
                            threshold=float(mask_hole_cc if svg_out_cc == 1 else 1),
                            message=(
                                f"Banner stencil layer lost apertures or split pieces during SVG compile "
                                f"(SVG outer={svg_out_cc}, holes={svg_hole_cc} vs mask outer={mask_out_cc}, holes={mask_hole_cc})."
                            ),
                        ).to_dict()
                    )
            elif mask_out_cc >= 2 and (svg_out_cc < mask_out_cc or svg_hole_cc < mask_hole_cc):
                qa["checks"]["10_peel_integrity"] = False
                severe_defects.append(
                    SevereDefect(
                        code="SEVERE_MISSING_GLYPH_COMPONENT" if svg_out_cc < mask_out_cc else "SEVERE_GLYPH_COUNTER_COLLAPSE",
                        category="typography",
                        target="banner_text_top_layer",
                        layer_idx=len(masks) - 1,
                        measured=float(svg_out_cc if svg_out_cc < mask_out_cc else svg_hole_cc),
                        threshold=float(mask_out_cc if svg_out_cc < mask_out_cc else mask_hole_cc),
                        message=(
                            f"Banner text layer lost glyph pieces or counter holes during SVG compile "
                            f"(SVG outer={svg_out_cc}, holes={svg_hole_cc} vs mask outer={mask_out_cc}, holes={mask_hole_cc})."
                        ),
                    ).to_dict()
                )

    qa["severe_defects"] = _dedupe_severe_defects(severe_defects)
    phys_checks = {k: v for k, v in qa["checks"].items() if not str(k).startswith(("11_", "12_"))}
    phys_passed = sum(1 for v in phys_checks.values() if v)
    phys_total = len(phys_checks) or len(qa["checks"])
    all_passed = all(bool(v) for v in qa["checks"].values())
    qa["score"] = f"{phys_passed}/{phys_total}"
    qa["overall"] = "FAIL" if (qa["severe_defects"] or not all_passed) else "PASS"

    if run_virtual_vm and svg_p.is_file():
        vm_report = simulate_virtual_cricut(
            svg_p,
            target_w_mm=float(target_w_mm),
            target_h_mm=float(target_h_mm),
            expect_pen=int(expect_pen),
            wasm_row=wasm_row,
            allow_multipiece_layers=sorted(verified_mp_set),
            pinned_tail=int(pinned_tail),
            run_wasm=False,
            text_layer_indices=[eff_text_layer_idx] if eff_text_layer_idx is not None else None,
            expected_text=clean_custom_text or None,
        )
        qa["metrics"]["virtual_cricut_vm"] = vm_report.to_dict()

    merged_failing_frags = dict(peel_report.get("failing_layer_fragments", {}) or {})
    for g_k, g_v in glitter_fragments.items():
        if g_k not in merged_failing_frags:
            merged_failing_frags[g_k] = g_v
    for c_k, c_v in contour_matte_fragments.items():
        if c_k not in merged_failing_frags:
            merged_failing_frags[c_k] = c_v

    return {
        "wasm": wasm_row,
        "qa": qa,
        "failing_layer_fragments": (
            merged_failing_frags
            if (
                qa["metrics"].get("peel_fractures", 0) > 0
                or qa["metrics"].get("ring_pinch_tears", 0) > 0
                or qa["metrics"].get("vanished_parts", 0) > 0
                or bool(glitter_fragments)
                or bool(contour_matte_fragments)
                or not qa["checks"].get("3_single_piece", True)
            )
            else {}
        ),
    }


certify_stack = certify


def audit_perceptual_fidelity(
    masks: List[Any],
    preview_25d_path: Optional[Path],
    *,
    peeler_result: Optional[Dict[str, Any]] = None,
    adaptation_plan: Optional[Dict[str, Any]] = None,
    adapted_rgb: Optional[Any] = None,
    source_rgb: Optional[Any] = None,
    prompt: str = "",
    pad_px: int = 0,
    frame_tail: int = 0,
    pinned_tail: int = 0,
    api_key: Optional[str] = None,
    transport: Optional[Any] = None,
    depth_viz_out_path: Optional[Path] = None,
    is_led: bool = False,
    mode: Optional[str] = None,
    hero_shift_dx_px: int = 0,
    hero_shift_dy_px: int = 0,
    interior_ppm: Optional[float] = None,
    ppm: Optional[float] = None,
    colors: Optional[Sequence[str]] = None,
    custom_text: Optional[str] = None,
    allow_multipiece_applique: Optional[bool] = None,
    text_style: Optional[str] = None,
    style_profile: str = "classic",
    ai_driver: Optional[Any] = None,
    layer_metadata: Optional[Sequence[Any]] = None,
    layer_meta: Optional[Sequence[Any]] = None,
    support_layer_indices: Optional[Any] = None,
    true_aperture_bboxes_px: Optional[Sequence[Any]] = None,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Run the 4 orthogonal perceptual validation gates (ordinal depth, focal hero solidity, zero-prior Blind-Eye VLM, heavily-weighted Master Aesthetic Judge)."""
    eff_layer_meta = layer_metadata if layer_metadata is not None else layer_meta
    gate_kw = _filter_kwargs(
        run_perceptual_validation_gate,
        {
            "layer_metadata": eff_layer_meta,
            "layer_meta": layer_meta if layer_meta is not None else eff_layer_meta,
            "support_layer_indices": support_layer_indices,
            "true_aperture_bboxes_px": true_aperture_bboxes_px,
            "object_assemblies": object_assemblies,
        },
    )
    return run_perceptual_validation_gate(
        masks,
        preview_25d_path,
        peeler_result=peeler_result,
        adaptation_plan=adaptation_plan,
        adapted_rgb=adapted_rgb,
        source_rgb=source_rgb,
        prompt=prompt,
        pad_px=int(pad_px),
        frame_tail=int(frame_tail),
        pinned_tail=int(pinned_tail),
        api_key=api_key,
        transport=transport,
        depth_viz_out_path=depth_viz_out_path,
        is_led=bool(is_led),
        mode=mode,
        hero_shift_dx_px=int(hero_shift_dx_px),
        hero_shift_dy_px=int(hero_shift_dy_px),
        interior_ppm=interior_ppm,
        ppm=ppm,
        colors=colors,
        custom_text=custom_text,
        allow_multipiece_applique=allow_multipiece_applique,
        text_style=text_style,
        style_profile=style_profile,
        ai_driver=ai_driver,
        **gate_kw,
    )


def simulate_virtual_cricut(
    svg_path_or_text: Union[str, Path],
    *,
    target_w_mm: Optional[float] = None,
    target_h_mm: Optional[float] = None,
    expect_pen: Optional[int] = None,
    wasm_audit_fn: Optional[WasmAuditFn] = None,
    wasm_row: Optional[Dict[str, Any]] = None,
    allow_multipiece_layers: Optional[Sequence[int]] = None,
    pinned_tail: int = 0,
    strict_cut_order: bool = False,
    strict_warnings: bool = False,
    run_wasm: bool = True,
    text_layer_indices: Optional[Sequence[int]] = None,
    expected_text: Optional[str] = None,
) -> VirtualCutReport:
    """Run deterministic Virtual Cricut Machine simulation (bytecode, kinematics, sheet physics, Design Space & WASM)."""
    return _run_virtual_cricut(
        svg_path_or_text,
        target_w_mm=target_w_mm,
        target_h_mm=target_h_mm,
        expect_pen=expect_pen,
        wasm_audit_fn=wasm_audit_fn,
        wasm_row=wasm_row,
        allow_multipiece_layers=allow_multipiece_layers,
        pinned_tail=pinned_tail,
        strict_cut_order=strict_cut_order,
        strict_warnings=strict_warnings,
        run_wasm=run_wasm,
        text_layer_indices=text_layer_indices,
        expected_text=expected_text,
    )


def format_aesthetic_restage_guidance(judge_result: Dict[str, Any]) -> str:
    """Format a failed Master Aesthetic Judge result into an upstream art-direction restage directive."""
    return _format_aesthetic_restage_guidance(judge_result)
