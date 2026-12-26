"""Deterministic isolated auditor for Hero Object Guarantee and Typography/Punctuation SVG integrity."""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from shapely.geometry import Polygon
from shapely.strtree import STRtree

from contracts import (
    HERO_GEOM_CIRC_THRESHOLD,
    HERO_MAX_HAUSDORFF_P95_MM,
    HERO_MAX_LOW_CONTRAST_PERIM_FRAC,
    HERO_MAX_RECESSED_HOLE_FRAC,
    HERO_MIN_CIRCULARITY_RETENTION,
    HERO_MIN_LARGEST_CC_SHARE,
    HERO_MIN_LOCAL_CONTRAST_DE,
    HERO_MIN_SHAPE_IOU,
    HERO_MIN_SOLIDITY_RETENTION,
    HERO_MIN_VISIBLE_AREA_MM2,
    HERO_MIN_VISIBLE_COVERAGE,
    MM_PER_PT,
    PUNCTUATION_MIN_DOT_AREA_MM2,
    STENCIL_MIN_BACKING_CONTRAST_DE,
    STENCIL_MIN_DOT_APERTURE_AREA_MM2,
    STENCIL_MIN_DOT_APERTURE_DIAM_MM,
    STENCIL_MIN_WEB_GAP_MM,
    SevereDefect,
    expected_text_component_spec,
    normalize_hex_color,
)
from vendor.py.audit_manufacturing_v7 import (
    AffineMat,
    IDENTITY_MAT,
    collect_svg_cut_and_pen_groups,
    parse_svg_len_pt,
    parse_svg_viewbox,
    sample_svg_path_rings,
)
from vendor.py.object_native_amodal import is_object_native_mode_enabled

_MIN_SPECK_MM2 = 0.45
_MIN_MASK_HOLE_MM2 = 0.50
_MIN_DOT_INSCRIBED_DIAM_MM = 1.15
_DOT_MAX_DX_MM = 2.0
_DOT_MIN_GAP_MM = 0.25
_DOT_MAX_GAP_MM = 5.0
_LOW_CONTRAST_PIXEL_DE = 18.0
_CRICUT_FILL_ATTR = "{http://developer.cricut.com/schemas/svg/v1}layerFillColorOriginal"

_EXPLICIT_TEXT_ID_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)
_STENCIL_ID_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil)(?:_|$)",
    re.IGNORECASE,
)
_FLAT_GLUE_ID_RE = re.compile(r"(?:^|_)flatglue(?:_|$)", re.IGNORECASE)
_SINGLE_STRUCT_ID_RE = re.compile(r"(?:^|_)(?:base|frame|led)(?:_|$)", re.IGNORECASE)

_SOLID_FG_HERO_RE = re.compile(
    r"\b("
    r"balloon|bauble|ornament|nutcracker|bird|cardinal|candle|boat|owl|fox|cat|wolf|"
    r"castle|train|cabin|hummingbird|koi|turtle|peacock|camper|van|surfboard|tree|palm|"
    r"lighthouse|deer|bear|whale|rocket|flower|rose|butterfly|dragon|knight|princess|"
    r"cake|snowman|santa|reindeer|sleigh|angel|wreath|bell|stocking|gift|present|lantern|"
    r"bridge|tower|turret|gateway|house|cottage|windmill|ship|sailboat|snowflake|poinsettia|"
    r"fireplace|mantel|garland|lotus|fish"
    r")s?\b",
    re.IGNORECASE,
)
_CELESTIAL_BACKDROP_RE = re.compile(
    r"\b(moon|stars?|aurora|sky|sun|clouds?|background|backdrop|border|frame|bezel|starlight|galaxy|nebula|horizon)\b",
    re.IGNORECASE,
)
_PLURAL_HERO_RE = re.compile(
    r"\b(snowflakes|baubles|ornaments|presents|gifts|stockings|candles|birds|seagulls|"
    r"lanterns|stars|berries|flowers|lotus\s+blossoms|blossoms|poinsettias|clouds|leaves|trees|balloons)\b",
    re.IGNORECASE,
)
_GEOM_HERO_RE = re.compile(
    r"\b(bauble|ornament|wreath|ring|circle|star|medallion|badge|balloon|moon|sun|snowflake)s?\b",
    re.IGNORECASE,
)
_SYMMETRIC_GEOM_HERO_RE = re.compile(
    r"\b(flower|blossom|poinsettia|petal|daisy|sunflower|lotus|snowflake|starburst|sunburst|"
    r"mandala|rosette|medallion|compass|star|pinwheel|kaleidoscope|wheel|wreath|floral|"
    r"ornament|bauble|heart|clover)s?\b",
    re.IGNORECASE,
)
_TERRAIN_SURFACE_HERO_RE = re.compile(
    r"\b(snow|snowdrift|snowbank|snowfield|terrain|ground|sky|hill|hills|bank|banks|"
    r"horizon|meadow|forest_floor|forest floor|ridge|water|river|lake|cloud|clouds)\b",
    re.IGNORECASE,
)
_ASYMMETRIC_ORGANIC_HERO_RE = re.compile(
    r"\b(wolf|fox|bear|deer|cat|dog|owl|bird|cardinal|eagle|hummingbird|peacock|whale|fish|"
    r"koi|turtle|dragon|knight|princess|santa|reindeer|sleigh|angel|snowman|pine|evergreen|"
    r"oak|maple|tree|forest|mountain|ridge|cliff|rock|hill|cloud|wave|ocean|sea|river|lake|"
    r"castle|turret|tower|house|cabin|cottage|lighthouse|bridge|ship|boat|sailboat|camper|"
    r"van|train|rocket|balloon|palm|landscape|silhouette|fire|flame|log|logs|stocking|lantern)s?\b",
    re.IGNORECASE,
)
HERO_MIN_MOTIF_SYMMETRY_IOU = 0.70
HERO_ADAPTED_SYMMETRY_IOU = 0.80
_OPEN_FRAME_HERO_RE = re.compile(
    r"(?<![a-z0-9])("
    r"arch_?surround|arch_?frame|window_?frame|door_?frame|archway|"
    r"wreath|ring|frame|portal|garland|rim|surround"
    r")s?(?![a-z0-9])",
    re.IGNORECASE,
)
_BACKDROP_ROLE_RE = re.compile(
    r"(?:^|_)(?:base|backing|backdrop|sky|background|frame|border|bezel|plaque|banner|greeting|text|letters)(?:_|$)",
    re.IGNORECASE,
)
_GENERIC_PLANE_SLICE_RE = re.compile(
    r"^(?:base[\s_]*backing|sky[\s_]*and[\s_]*glow[\s_]*backing|mid[\s_]*plane[\s_]*\d+|depth[\s_]*plane[\s_]*\d+|foreground[\s_]*accent|foreground[\s_]*hero|background[\s_]*plane[\s_]*\d+|layer[\s_]*\d+)$",
    re.IGNORECASE,
)
_HEX6_RE = re.compile(r"#([0-9A-Fa-f]{6})\b")
_STYLE_FILL_RE = re.compile(r"(?:^|;)\s*fill\s*:\s*([^;]+)", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Color & Polygon Geometry Primitives
# ---------------------------------------------------------------------------

def _hex_to_rgb_tuple(hx: str) -> Tuple[int, int, int]:
    """Convert '#RRGGBB' hex string into an (R, G, B) uint8 tuple (defaults to mid-gray on invalid input)."""
    try:
        clean = normalize_hex_color(hx)
    except ValueError:
        return (128, 128, 128)
    return (int(clean[1:3], 16), int(clean[3:5], 16), int(clean[5:7], 16))


def _rgb_array_to_cielab(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image (H, W, 3) to float32 CIE L*a*b* with L* in [0,100] and a*,b* in [-128,127]."""
    lab_cv = cv2.cvtColor(np.ascontiguousarray(rgb_u8, dtype=np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_cv[..., 0] *= 100.0 / 255.0
    lab_cv[..., 1] -= 128.0
    lab_cv[..., 2] -= 128.0
    return lab_cv


def _hex_to_cielab(hx: str) -> np.ndarray:
    """Convert '#RRGGBB' hex color to a float32 (3,) CIE L*a*b* vector."""
    rgb = np.array([[list(_hex_to_rgb_tuple(hx))]], dtype=np.uint8)
    return _rgb_array_to_cielab(rgb)[0, 0]


def _flatten_valid_polygons(geom: Any, min_area: float = 1e-4) -> List[Polygon]:
    """Repair and flatten any Shapely geometry into valid non-empty Polygons above min_area."""
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = geom.buffer(0)
    if geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom] if float(geom.area) > min_area else []
    out: List[Polygon] = []
    for part in getattr(geom, "geoms", ()):
        if part.geom_type == "Polygon" and float(part.area) > min_area:
            out.append(part)
        elif part.geom_type in ("MultiPolygon", "GeometryCollection"):
            out.extend(_flatten_valid_polygons(part, min_area=min_area))
    return out


def _inscribed_diameter_mm(poly: Polygon) -> float:
    """Compute exact 2 * max inscribed circle radius of a millimeter Polygon via binary search on buffer(-r)."""
    if poly is None or poly.is_empty or float(poly.area) <= 1e-6:
        return 0.0
    x0, y0, x1, y1 = poly.bounds
    hi = 0.5 * min(float(x1 - x0), float(y1 - y0))
    if hi <= 1e-6:
        return 0.0
    lo = 0.0
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        if poly.buffer(-mid, quad_segs=4).is_empty:
            hi = mid
        else:
            lo = mid
    return 2.0 * lo


def _extract_fill_hex_from_el(el: ET.Element) -> str:
    """Extract normalized '#RRGGBB' fill hex from an SVG shape element's fill, style, or cricut attribute."""
    for raw in (
        el.attrib.get("fill"),
        el.attrib.get(_CRICUT_FILL_ATTR),
    ):
        if raw:
            m = _HEX6_RE.search(str(raw))
            if m:
                return "#" + m.group(1).upper()
    style = el.attrib.get("style") or ""
    ms = _STYLE_FILL_RE.search(style)
    if ms:
        m = _HEX6_RE.search(ms.group(1))
        if m:
            return "#" + m.group(1).upper()
    return ""


def _sample_shape_element_rings_mm(el: ET.Element, mat: AffineMat) -> List[Polygon]:
    """Sample a cut SVG shape element (<path>, <rect>, <polygon>, <circle>, <ellipse>) into millimeter Polygons."""
    tag = el.tag.rsplit("}", 1)[-1].lower() if isinstance(el.tag, str) else ""
    ring_pt_lists: List[List[Tuple[float, float]]] = []

    if tag == "path":
        d_str = el.attrib.get("d") or ""
        for pts, _closed in sample_svg_path_rings(d_str, mat=mat, cubic_steps=8, quad_steps=6, arc_steps_per_90deg=8):
            if len(pts) >= 3:
                ring_pt_lists.append(pts)
    elif tag == "rect":
        x = parse_svg_len_pt(el.attrib.get("x"))
        y = parse_svg_len_pt(el.attrib.get("y"))
        w = parse_svg_len_pt(el.attrib.get("width"))
        h = parse_svg_len_pt(el.attrib.get("height"))
        if w > 0.0 and h > 0.0:
            a, b, c, d, e, f = mat
            raw = [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]
            ring_pt_lists.append([(a * px + c * py + e, b * px + d * py + f) for px, py in raw])
    elif tag in ("circle", "ellipse"):
        cx = parse_svg_len_pt(el.attrib.get("cx"))
        cy = parse_svg_len_pt(el.attrib.get("cy"))
        rx = parse_svg_len_pt(el.attrib.get("r" if tag == "circle" else "rx"))
        ry = parse_svg_len_pt(el.attrib.get("r" if tag == "circle" else "ry"))
        if rx > 0.0 and ry > 0.0:
            a, b, c, d, e, f = mat
            pts: List[Tuple[float, float]] = []
            for k in range(32):
                th = 2.0 * math.pi * (k / 32.0)
                px, py = cx + rx * math.cos(th), cy + ry * math.sin(th)
                pts.append((a * px + c * py + e, b * px + d * py + f))
            ring_pt_lists.append(pts)
    elif tag == "polygon":
        nums = [float(t) for t in re.findall(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", el.attrib.get("points") or "")]
        if len(nums) >= 6:
            a, b, c, d, e, f = mat
            ring_pt_lists.append([
                (a * nums[i] + c * nums[i + 1] + e, b * nums[i] + d * nums[i + 1] + f)
                for i in range(0, len(nums) - 1, 2)
            ])

    polys: List[Polygon] = []
    for pts_pt in ring_pt_lists:
        pts_mm = [(px * MM_PER_PT, py * MM_PER_PT) for px, py in pts_pt]
        if len(pts_mm) < 3:
            continue
        try:
            poly = Polygon(pts_mm)
        except Exception:
            continue
        polys.extend(_flatten_valid_polygons(poly, min_area=1e-4))
    return polys


def _compute_ring_nesting(rings: List[Polygon]) -> Tuple[List[int], List[Optional[int]]]:
    """Compute exact containment nesting depth and immediate parent index for each ring Polygon."""
    n = len(rings)
    depths = [0] * n
    parents: List[Optional[int]] = [None] * n
    if n <= 1:
        return depths, parents

    rep_pts = [r.representative_point() for r in rings]
    areas = [float(r.area) for r in rings]
    tree = STRtree(rings)
    for j in range(n):
        aj = areas[j]
        enclosing: List[int] = []
        for cand in tree.query(rep_pts[j]):
            i = int(cand)
            if i == j or areas[i] <= aj * 1.001:
                continue
            if rings[i].contains(rep_pts[j]):
                enclosing.append(i)
        depths[j] = len(enclosing)
        if enclosing:
            parents[j] = min(enclosing, key=lambda idx: areas[idx])
    return depths, parents


def _svg_root_viewbox_mat_pt(root: ET.Element) -> AffineMat:
    """Return affine transform mapping SVG root user coordinates into SVG pt space."""
    vb = parse_svg_viewbox(root)
    w_pt = parse_svg_len_pt(root.attrib.get("width"))
    h_pt = parse_svg_len_pt(root.attrib.get("height"))
    if vb is None:
        return IDENTITY_MAT
    min_x, min_y, vb_w, vb_h = vb
    sx = (w_pt / vb_w) if (w_pt > 0.0 and vb_w > 0.0) else 1.0
    sy = (h_pt / vb_h) if (h_pt > 0.0 and vb_h > 0.0) else 1.0
    return (sx, 0.0, 0.0, sy, -min_x * sx, -min_y * sy)


# ---------------------------------------------------------------------------
# Public SVG Parsing & Rasterization API
# ---------------------------------------------------------------------------

def count_svg_outer_and_hole_components(d_str: str, min_hole_mm2: float = _MIN_SPECK_MM2) -> Tuple[int, int]:
    """Count exact (outer_cc, real_hole_cc) from one SVG path `d` string in pt units using polygon nesting depth."""
    if not d_str or not str(d_str).strip():
        return 0, 0
    rings: List[Polygon] = []
    for pts, _closed in sample_svg_path_rings(str(d_str), mat=IDENTITY_MAT, cubic_steps=8, quad_steps=6, arc_steps_per_90deg=8):
        if len(pts) < 3:
            continue
        pts_mm = [(px * MM_PER_PT, py * MM_PER_PT) for px, py in pts]
        try:
            poly = Polygon(pts_mm)
        except Exception:
            continue
        rings.extend(_flatten_valid_polygons(poly, min_area=1e-4))
    if not rings:
        return 0, 0
    depths, _ = _compute_ring_nesting(rings)
    floor = max(0.0, float(min_hole_mm2))
    outer_cc = sum(1 for r, dp in zip(rings, depths) if dp % 2 == 0 and float(r.area) >= floor)
    real_hole_cc = sum(1 for r, dp in zip(rings, depths) if dp % 2 == 1 and float(r.area) >= floor)
    return outer_cc, real_hole_cc


def parse_svg_cut_layers_to_polygons(svg_text: str) -> List[Dict[str, Any]]:
    """Parse SVG `<g>` Cut layers in document order into millimeter Shapely outer, hole, and composite Polygons."""
    if not svg_text or not str(svg_text).strip():
        return []
    root = ET.fromstring(str(svg_text))
    base_mat = _svg_root_viewbox_mat_pt(root)
    svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=base_mat)

    parsed: List[Dict[str, Any]] = []
    for layer_idx, (layer_id, shapes) in enumerate(svg_struct["cut_groups"]):
        fill_hex = ""
        rings: List[Polygon] = []
        for el, mat in shapes:
            if not fill_hex:
                fill_hex = _extract_fill_hex_from_el(el)
            rings.extend(_sample_shape_element_rings_mm(el, mat))

        depths, parents = _compute_ring_nesting(rings)
        kept_outer_idxs = [i for i, (r, dp) in enumerate(zip(rings, depths)) if dp % 2 == 0 and float(r.area) >= _MIN_SPECK_MM2]
        kept_hole_idxs = [i for i, (r, dp) in enumerate(zip(rings, depths)) if dp % 2 == 1 and float(r.area) >= _MIN_SPECK_MM2]
        outer_polys = [rings[i] for i in kept_outer_idxs]
        hole_polys = [rings[i] for i in kept_hole_idxs]

        holes_by_parent: Dict[int, List[Polygon]] = {}
        for h_i in kept_hole_idxs:
            p_i = parents[h_i]
            if p_i is not None:
                holes_by_parent.setdefault(p_i, []).append(rings[h_i])

        all_polys: List[Polygon] = []
        for o_i in kept_outer_idxs:
            shell = rings[o_i]
            child_holes = holes_by_parent.get(o_i, [])
            try:
                comp = Polygon(shell.exterior.coords, [h.exterior.coords for h in child_holes])
            except Exception:
                comp = shell
            all_polys.extend(_flatten_valid_polygons(comp, min_area=_MIN_SPECK_MM2))

        rings_with_depth = [
            (rings[i], depths[i])
            for i in range(len(rings))
            if float(rings[i].area) >= _MIN_SPECK_MM2
        ]
        parsed.append({
            "layer_idx": layer_idx,
            "layer_id": str(layer_id),
            "fill_hex": fill_hex,
            "is_draw": False,
            "outer_polys": outer_polys,
            "hole_polys": hole_polys,
            "all_polys": all_polys,
            "outer_count": len(outer_polys),
            "hole_count": len(hole_polys),
            "_rings_with_depth": rings_with_depth,
        })
    return parsed


def _rasterize_parsed_layers(
    parsed_layers: Sequence[Dict[str, Any]],
    w_mm: float,
    h_mm: float,
    ppm: float = 8.0,
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """Rasterize parsed millimeter layer dicts onto `(H, W)` uint8 masks with exact nested hole punching."""
    ppm_f = max(1e-3, float(ppm))
    h_px = max(1, int(round(float(h_mm) * ppm_f)))
    w_px = max(1, int(round(float(w_mm) * ppm_f)))

    svg_masks: List[np.ndarray] = []
    svg_hexes: List[str] = []
    svg_ids: List[str] = []

    for layer in parsed_layers:
        mask = np.zeros((h_px, w_px), dtype=np.uint8)
        rings_with_depth = layer.get("_rings_with_depth")
        if rings_with_depth:
            for poly, depth in sorted(rings_with_depth, key=lambda item: item[1]):
                color = 255 if (int(depth) % 2 == 0) else 0
                pts_px = np.round(np.asarray(poly.exterior.coords, dtype=np.float64) * ppm_f).astype(np.int32)
                if len(pts_px) >= 3:
                    cv2.fillPoly(mask, [pts_px], color)
        else:
            for poly in sorted(layer.get("all_polys") or [], key=lambda p: float(p.area), reverse=True):
                ext = np.round(np.asarray(poly.exterior.coords, dtype=np.float64) * ppm_f).astype(np.int32)
                if len(ext) >= 3:
                    cv2.fillPoly(mask, [ext], 255)
                for interior in poly.interiors:
                    hole_pts = np.round(np.asarray(interior.coords, dtype=np.float64) * ppm_f).astype(np.int32)
                    if len(hole_pts) >= 3:
                        cv2.fillPoly(mask, [hole_pts], 0)
        svg_masks.append(mask)
        svg_hexes.append(str(layer.get("fill_hex") or ""))
        svg_ids.append(str(layer.get("layer_id") or ""))

    return svg_masks, svg_hexes, svg_ids


def rasterize_svg_layers_mm(
    svg_text: str,
    w_mm: float,
    h_mm: float,
    ppm: float = 8.0,
) -> Tuple[List[np.ndarray], List[str], List[str]]:
    """Rasterize every compiled Cut layer from `svg_text` onto exact `(H, W)` uint8 masks at `ppm` px/mm."""
    parsed = parse_svg_cut_layers_to_polygons(svg_text)
    return _rasterize_parsed_layers(parsed, w_mm, h_mm, ppm=ppm)


# ---------------------------------------------------------------------------
# Stack Role Identification Helpers (Frames, Plaques, Text Layers)
# ---------------------------------------------------------------------------

def _is_frame_bezel_layer(layer: Dict[str, Any], w_mm: float, h_mm: float) -> bool:
    """Return True when a parsed layer is an outer full-canvas symmetrical MatFrame bevel with a central aperture."""
    if layer.get("outer_count", 0) != 1 or layer.get("hole_count", 0) < 1:
        return False
    outer = layer["outer_polys"][0]
    x0, y0, x1, y1 = outer.bounds
    bw, bh = float(x1 - x0), float(y1 - y0)
    canvas_area = max(1.0, float(w_mm) * float(h_mm))
    if bw < 0.92 * float(w_mm) or bh < 0.92 * float(h_mm):
        return False
    # MatFrame bevels contain 1 dominant central aperture (+ optional small corner registration pinholes
    # and/or symmetrical botanical/mandala corner filigree cutouts <= 0.12 * dominant_ap.area).
    holes = layer["hole_polys"]
    large_holes = [hp for hp in holes if float(hp.area) >= 12.0]
    if not large_holes:
        return False
    ap = max(large_holes, key=lambda hp: float(hp.area))
    ap_area = float(ap.area)
    if ap_area < 0.20 * canvas_area:
        return False
    extra_holes = [hp for hp in large_holes if hp is not ap]
    if extra_holes:
        if any(float(hp.area) > 0.12 * ap_area for hp in extra_holes):
            return False
        if sum(float(hp.area) for hp in extra_holes) > 0.25 * ap_area:
            return False
    # True MatFrame apertures are horizontally centered and symmetric (unlike interior frame-anchored tree/cliff layers)
    ax0, ay0, ax1, ay1 = ap.bounds
    left_margin = float(ax0 - x0)
    right_margin = float(x1 - ax1)
    if extra_holes and (
        left_margin < 2.0
        or right_margin < 2.0
        or float(ay0 - y0) < 2.0
        or float(y1 - ay1) < 2.0
    ):
        return False
    if abs(left_margin - right_margin) > max(3.5, 0.05 * float(w_mm)):
        return False
    cx_ap = float(ap.centroid.x)
    cx_outer = 0.5 * float(x0 + x1)
    if abs(cx_ap - cx_outer) > max(3.5, 0.05 * float(w_mm)):
        return False
    return True


def _find_top_frame_indices(
    parsed_layers: Sequence[Dict[str, Any]],
    w_mm: float,
    h_mm: float,
    mode: str = "shadowbox_framed",
) -> List[int]:
    """Identify contiguous outer MatFrame bevel layers at the top of the SVG stack (capped by mode overhead)."""
    max_frames = {
        "shadowbox_framed": 3,
        "photo_shadowbox": 2,
        "led_lightbox": 1,
    }.get(str(mode or "").strip().lower(), 0)
    if max_frames <= 0:
        return []
    frame_idxs: List[int] = []
    for idx in range(len(parsed_layers) - 1, -1, -1):
        if len(frame_idxs) >= max_frames:
            break
        if _is_frame_bezel_layer(parsed_layers[idx], w_mm, h_mm):
            frame_idxs.append(idx)
        else:
            break
    frame_idxs.reverse()
    return frame_idxs


def _layer_fits_inside_plaque(
    cand_layer: Dict[str, Any],
    plaque_layer: Dict[str, Any],
    w_mm: float,
    h_mm: float,
) -> bool:
    """Return True when `plaque_layer` is a compact single-piece backing enclosing >=80% of `cand_layer` pieces."""
    if plaque_layer.get("outer_count", 0) != 1:
        return False
    plaque_poly = plaque_layer["outer_polys"][0]
    canvas_area = max(1.0, float(w_mm) * float(h_mm))
    if float(plaque_poly.area) >= 0.45 * canvas_area:
        return False
    outers = cand_layer.get("outer_polys") or []
    if not outers:
        return False
    px0, py0, px1, py1 = plaque_poly.bounds
    inside = 0
    for poly in outers:
        cx, cy = float(poly.centroid.x), float(poly.centroid.y)
        if (px0 - 1.0) <= cx <= (px1 + 1.0) and (py0 - 1.0) <= cy <= (py1 + 1.0):
            inside += 1
    return (inside / float(len(outers))) >= 0.80


def _is_stencil_plaque_pair(
    top_layer: Dict[str, Any],
    backing_layer: Dict[str, Any],
    w_mm: float,
    h_mm: float,
) -> bool:
    """Return True when `top_layer` is a compact stencil-window plaque seated on solid `backing_layer`."""
    if int(backing_layer.get("outer_count", 0)) != 1 or int(backing_layer.get("hole_count", 0)) != 0:
        return False
    if int(top_layer.get("hole_count", 0)) < 2:
        return False
    top_d0 = [p for p, dp in (top_layer.get("_rings_with_depth") or []) if int(dp) == 0]
    if len(top_d0) != 1:
        return False
    canvas_area = max(1.0, float(w_mm) * float(h_mm))
    back_poly = backing_layer["outer_polys"][0]
    top_poly = top_d0[0]
    if float(back_poly.area) >= 0.45 * canvas_area or float(top_poly.area) >= 0.45 * canvas_area:
        return False
    bx0, by0, bx1, by1 = back_poly.bounds
    tx0, ty0, tx1, ty1 = top_poly.bounds
    if not (
        (bx0 - 2.5) <= tx0 and tx1 <= (bx1 + 2.5)
        and (by0 - 2.5) <= ty0 and ty1 <= (by1 + 2.5)
    ):
        return False
    # Verify horizontal rectangular plaque aspect unless explicitly tagged as stencil/text
    lid = str(top_layer.get("layer_id") or "")
    if not _EXPLICIT_TEXT_ID_RE.search(lid):
        bw, bh = float(bx1 - bx0), float(by1 - by0)
        if bh <= 1e-3 or (bw / bh) < 1.8:
            return False
        if float(back_poly.area) / max(1e-3, bw * bh) < 0.72:
            return False
    return True


def _detect_text_layer_idx(parsed_layers: Sequence[Dict[str, Any]], w_mm: float, h_mm: float) -> Optional[int]:
    """Auto-detect the banner/greeting text layer (stencil-window plaque or loose letters), ignoring MatFrame bevels."""
    if not parsed_layers:
        return None
    frame_set = set(_find_top_frame_indices(parsed_layers, w_mm, h_mm))
    non_frame = [i for i in range(len(parsed_layers)) if i not in frame_set]
    if not non_frame:
        return len(parsed_layers) - 1

    # 1. Explicit Stencil/Text/Letters/Banner/Greeting ID (topmost non-frame)
    for idx in reversed(non_frame):
        lid = str(parsed_layers[idx].get("layer_id") or "")
        if _EXPLICIT_TEXT_ID_RE.search(lid) and parsed_layers[idx].get("outer_count", 0) >= 1:
            return idx

    # 2. Topmost plaque-seated text layer (either single-piece stencil-window plaque OR loose FlatGlue letters)
    for idx in reversed(non_frame):
        if idx <= 0:
            continue
        if _is_stencil_plaque_pair(parsed_layers[idx], parsed_layers[idx - 1], w_mm, h_mm):
            return idx
        lid = str(parsed_layers[idx].get("layer_id") or "")
        if _FLAT_GLUE_ID_RE.search(lid) and not _SINGLE_STRUCT_ID_RE.search(lid):
            if parsed_layers[idx].get("outer_count", 0) >= 2:
                if _layer_fits_inside_plaque(parsed_layers[idx], parsed_layers[idx - 1], w_mm, h_mm):
                    return idx

    # 3. Topmost FlatGlue multi-piece layer
    for idx in reversed(non_frame):
        lid = str(parsed_layers[idx].get("layer_id") or "")
        if _FLAT_GLUE_ID_RE.search(lid) and not _SINGLE_STRUCT_ID_RE.search(lid):
            if parsed_layers[idx].get("outer_count", 0) >= 2:
                return idx

    # 4. Topmost non-frame multi-piece layer
    for idx in reversed(non_frame):
        if parsed_layers[idx].get("outer_count", 0) >= 2:
            return idx

    return non_frame[-1]


# ---------------------------------------------------------------------------
# Public Typography & Punctuation Integrity Auditor
# ---------------------------------------------------------------------------

def _count_mask_outer_and_hole_cc(
    mask: np.ndarray,
    w_mm: float,
    h_mm: float,
    min_outer_mm2: float = _MIN_SPECK_MM2,
    min_hole_mm2: float = _MIN_MASK_HOLE_MM2,
) -> Tuple[int, int]:
    """Measure exact (outer_cc, real_hole_cc) on a binary mask using full contour nesting hierarchy."""
    if mask is None or mask.ndim < 2 or mask.shape[0] < 2 or mask.shape[1] < 2:
        return 0, 0
    mh, mw = mask.shape[:2]
    px_area_mm2 = (float(w_mm) / float(mw)) * (float(h_mm) / float(mh))
    bin_u8 = (mask > 0).astype(np.uint8)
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
            if area_mm2 >= min_outer_mm2:
                outer_cc += 1
        else:
            if area_mm2 >= min_hole_mm2:
                hole_cc += 1
    return outer_cc, hole_cc


def _cluster_polygons_into_text_lines(outer_polys: Sequence[Polygon]) -> List[List[int]]:
    """Cluster SVG outer glyph polygons into horizontal text lines using vertical band overlap."""
    if not outer_polys:
        return []
    boxes = [p.bounds for p in outer_polys]
    heights = [float(b[3] - b[1]) for b in boxes]
    max_h = max(heights, default=1.0)

    # Seed line vertical bands from tall glyphs (>= 45% of max glyph height), excluding compact round tittles/dots
    # so lowercase/punctuation strings like 'i j : ;' never split tittles into a separate line above their stems.
    widths = [float(b[2] - b[0]) for b in boxes]
    tall_idxs = sorted(
        [
            i
            for i, (h, w) in enumerate(zip(heights, widths))
            if h >= 0.45 * max_h and not (h <= 3.2 and h <= 1.30 * max(w, 1e-6) and h < 0.62 * max_h)
        ],
        key=lambda i: 0.5 * (boxes[i][1] + boxes[i][3]),
    )
    if not tall_idxs:
        tall_idxs = sorted(range(len(outer_polys)), key=lambda i: 0.5 * (boxes[i][1] + boxes[i][3]))

    bands: List[List[float]] = []  # [y0, y1]
    lines: List[List[int]] = []
    # For punctuation-only lines (e.g. ': ;' with no tall letters), bridge compact vertical dot stacks into one band.
    band_bridge = 3.5 if max_h <= 4.5 else 0.0
    for idx in tall_idxs:
        y0, y1 = float(boxes[idx][1]), float(boxes[idx][3])
        placed = False
        for b_i, band in enumerate(bands):
            overlap = min(y1, band[1]) - max(y0, band[0])
            if overlap > -band_bridge:
                band[0] = min(band[0], y0)
                band[1] = max(band[1], y1)
                lines[b_i].append(idx)
                placed = True
                break
        if not placed:
            bands.append([y0, y1])
            lines.append([idx])

    assigned = {i for ln in lines for i in ln}
    for idx in range(len(outer_polys)):
        if idx in assigned:
            continue
        cy = 0.5 * float(boxes[idx][1] + boxes[idx][3])
        best_line = 0
        best_dist = float("inf")
        for b_i, (by0, by1) in enumerate(bands):
            if by0 <= cy <= by1:
                dist = 0.0
            else:
                dist = min(abs(cy - by0), abs(cy - by1))
            if dist < best_dist:
                best_dist = dist
                best_line = b_i
        lines[best_line].append(idx)

    for ln in lines:
        ln.sort(key=lambda i: (0.5 * (boxes[i][0] + boxes[i][2]), boxes[i][1]))
    return lines


def _verify_punctuation_dot_pairs(
    glyph_polys: Sequence[Polygon],
    dot_pairs: Sequence[Dict[str, Any]],
    *,
    min_dot_area_mm2: float = PUNCTUATION_MIN_DOT_AREA_MM2,
    min_dot_diam_mm: float = _MIN_DOT_INSCRIBED_DIAM_MM,
    min_gap_mm: float = _DOT_MIN_GAP_MM,
    max_gap_mm: float = _DOT_MAX_GAP_MM,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Spatially verify vertically paired (stem, dot) columns for '!', '?', 'i', 'j', ':', ';'.

    Works identically on loose-letter outer polygons and stencil-window cutout aperture polygons.
    Returns `(matched_pairs, missing_dot_specs)`.
    """
    if not dot_pairs:
        return [], []
    lines = _cluster_polygons_into_text_lines(glyph_polys)
    geom_meta = []
    for p in glyph_polys:
        x0, y0, x1, y1 = p.bounds
        geom_meta.append({
            "x0": float(x0),
            "y0": float(y0),
            "x1": float(x1),
            "y1": float(y1),
            "cx": 0.5 * float(x0 + x1),
            "cy": 0.5 * float(y0 + y1),
            "bw": float(x1 - x0),
            "bh": float(y1 - y0),
            "area": float(p.area),
            "ins_diam": _inscribed_diameter_mm(p),
        })

    # Discover all valid vertical candidate pairs per relation inside each text line
    candidates_by_rel: Dict[str, List[Tuple[float, int, int, float]]] = {
        "below": [],
        "above": [],
        "stacked": [],
    }
    for line_idxs in lines:
        line_max_h = max((geom_meta[i]["bh"] for i in line_idxs), default=1.0)
        for pos_a in range(len(line_idxs)):
            ia = line_idxs[pos_a]
            ma = geom_meta[ia]
            for pos_b in range(pos_a + 1, len(line_idxs)):
                ib = line_idxs[pos_b]
                mb = geom_meta[ib]
                # Order upper -> lower
                if ma["cy"] <= mb["cy"]:
                    up_i, lo_i, mu, ml = ia, ib, ma, mb
                else:
                    up_i, lo_i, mu, ml = ib, ia, mb, ma

                dx = abs(mu["cx"] - ml["cx"])
                if dx > _DOT_MAX_DX_MM:
                    continue
                gap = ml["y0"] - mu["y1"]
                if not (float(min_gap_mm) <= gap <= float(max_gap_mm)):
                    continue

                # Polarity "below" (!, ?): taller/wider stem or hook on top, solid dot below
                if (
                    ml["area"] >= float(min_dot_area_mm2)
                    and ml["ins_diam"] >= float(min_dot_diam_mm)
                    and (
                        mu["bh"] >= ml["bh"] * 1.12
                        or mu["area"] >= ml["area"] * 1.18
                        or mu["bw"] >= ml["bw"] * 1.22
                    )
                ):
                    candidates_by_rel["below"].append((dx + 0.1 * gap, up_i, lo_i, gap))

                # Polarity "above" (i, j): solid tittle dot on top, taller letter stem below
                if (
                    mu["area"] >= float(min_dot_area_mm2)
                    and mu["ins_diam"] >= float(min_dot_diam_mm)
                    and ml["bh"] >= 0.48 * line_max_h
                    and (ml["bh"] >= mu["bh"] * 1.25 or ml["area"] >= mu["area"] * 1.30)
                ):
                    candidates_by_rel["above"].append((dx + 0.1 * gap, up_i, lo_i, gap))

                # Polarity "stacked" (:, ;): two compact marks vertically stacked in one column
                min_h = max(1e-6, min(mu["bh"], ml["bh"]))
                max_h_pair = max(mu["bh"], ml["bh"])
                if (
                    mu["area"] >= float(min_dot_area_mm2)
                    and ml["area"] >= float(min_dot_area_mm2)
                    and mu["ins_diam"] >= float(min_dot_diam_mm)
                    and ml["ins_diam"] >= float(min_dot_diam_mm)
                    and (max_h_pair / min_h) <= 2.3
                    and ((mu["bh"] <= 0.65 * line_max_h and ml["bh"] <= 0.65 * line_max_h) or line_max_h <= 4.5)
                ):
                    candidates_by_rel["stacked"].append(
                        (dx + 0.1 * gap + 0.6 * (max_h_pair / min_h - 1.0), up_i, lo_i, gap)
                    )

    for rel in candidates_by_rel:
        candidates_by_rel[rel].sort(key=lambda item: item[0])

    used_polys: set[int] = set()
    matched: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []

    # Match compact stacked marks (':', ';') before 'above' ('i', 'j') so ';' is never stolen by a curved 'j'.
    ordered_dps = sorted(dot_pairs, key=lambda d: (0 if str(d.get("relation")) == "stacked" else 1, int(d.get("char_idx", 0))))
    for dp in ordered_dps:
        rel = str(dp["relation"])
        chosen = None
        for score, up_i, lo_i, gap in candidates_by_rel.get(rel, []):
            if up_i in used_polys or lo_i in used_polys:
                continue
            chosen = (up_i, lo_i, gap)
            break
        if chosen is not None:
            up_i, lo_i, gap = chosen
            used_polys.add(up_i)
            used_polys.add(lo_i)
            dot_meta = geom_meta[lo_i] if rel == "below" else geom_meta[up_i]
            matched.append({
                "char": dp["char"],
                "char_idx": dp["char_idx"],
                "relation": rel,
                "gap_mm": round(gap, 3),
                "dot_area_mm2": round(dot_meta["area"], 3),
                "dot_diam_mm": round(dot_meta["ins_diam"], 3),
            })
        else:
            missing.append(dict(dp))

    matched.sort(key=lambda d: int(d.get("char_idx", 0)))
    missing.sort(key=lambda d: int(d.get("char_idx", 0)))
    return matched, missing


def _resolve_text_layer_style(
    svg_layer: Dict[str, Any],
    explicit_style: Optional[str] = None,
) -> str:
    """Classify a text layer as 'stencil_cutout' (1-piece inverted window plaque) or legacy 'loose_letters'."""
    if explicit_style in ("stencil_cutout", "loose_letters"):
        return str(explicit_style)
    lid = str(svg_layer.get("layer_id") or "")
    if _STENCIL_ID_RE.search(lid):
        return "stencil_cutout"
    d0_outers = [p for p, dp in (svg_layer.get("_rings_with_depth") or []) if int(dp) == 0]
    svg_holes = int(svg_layer.get("hole_count", 0))
    if len(d0_outers) == 1 and svg_holes >= 2:
        return "stencil_cutout"
    return "loose_letters"


def _expected_script_word_group_count(rendered_text: str) -> int:
    """Count minimum connected outer pieces/apertures expected for cursive script_bold text."""
    clean = " ".join(str(rendered_text or "").strip().split())
    if not clean:
        return 0
    total = 0
    for token in clean.split(" "):
        if not token:
            continue
        in_word = False
        for ch in token:
            if ch.isalnum():
                if not in_word:
                    total += 1
                    in_word = True
                if ch in ("i", "j"):
                    total += 1
            else:
                in_word = False
                if ch in ("!", "?"):
                    total += 2
                elif ch in (":", ";"):
                    total += 2
                else:
                    total += 1
    return max(1, total)


def _verify_script_ij_tittles(
    glyph_polys: Sequence[Polygon],
    rendered_text: str,
    *,
    min_dot_area_mm2: float,
    min_dot_diam_mm: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Verify lowercase i/j tittle dots sit above cursive word polygons when letters are joined."""
    ij_chars = [
        {"char_idx": idx, "char": ch, "relation": "above"}
        for idx, ch in enumerate(ch for ch in rendered_text if not ch.isspace())
        if ch in ("i", "j")
    ]
    if not ij_chars:
        return [], []
    meta = []
    for p in glyph_polys:
        x0, y0, x1, y1 = p.bounds
        meta.append({
            "x0": float(x0),
            "y0": float(y0),
            "x1": float(x1),
            "y1": float(y1),
            "cx": 0.5 * float(x0 + x1),
            "cy": 0.5 * float(y0 + y1),
            "area": float(p.area),
            "ins_diam": _inscribed_diameter_mm(p),
        })
    lines = _cluster_polygons_into_text_lines(glyph_polys)
    used_dots: set[int] = set()
    matched: List[Dict[str, Any]] = []
    missing: List[Dict[str, Any]] = []
    for dp in ij_chars:
        found_idx: Optional[int] = None
        for ln in lines:
            for d_i in ln:
                if d_i in used_dots:
                    continue
                md = meta[d_i]
                if md["area"] < float(min_dot_area_mm2) or md["ins_diam"] < float(min_dot_diam_mm):
                    continue
                for w_i in ln:
                    if w_i == d_i:
                        continue
                    mw = meta[w_i]
                    if mw["area"] >= md["area"] * 1.45 and (mw["x0"] - 1.5) <= md["cx"] <= (mw["x1"] + 1.5) and md["cy"] < mw["cy"]:
                        found_idx = d_i
                        break
                if found_idx is not None:
                    break
            if found_idx is not None:
                break
        if found_idx is not None:
            used_dots.add(found_idx)
            matched.append({**dp, "dot_area_mm2": round(meta[found_idx]["area"], 3)})
        else:
            missing.append(dict(dp))
    return matched, missing


def audit_typography_punctuation_integrity(
    custom_text: str,
    masks: List[np.ndarray],
    svg_text: str,
    w_mm: float,
    h_mm: float,
    text_layer_idx: Optional[int] = None,
    banner_uppercase: bool = True,
    expected_mask_outer_cc: Optional[int] = None,
    expected_mask_holes: Optional[int] = None,
    text_style: Optional[str] = None,
    font_style: str = "auto",
    lettering_mode: str = "stencil_cutout",
) -> Dict[str, Any]:
    """Audit banner/greeting typography (stencil-window plaques, expressive fonts, script_bold, and applique_letters)."""
    clean_text = " ".join((custom_text or "").strip().split())
    if not clean_text:
        return {"applicable": False, "passed": True, "severe_defects": []}

    norm_font_style = str(font_style or "auto").strip().lower() or "auto"
    norm_lettering_mode = str(lettering_mode or "stencil_cutout").strip().lower() or "stencil_cutout"
    is_script_bold = norm_font_style == "script_bold"
    rendered_text = clean_text.upper() if banner_uppercase else clean_text
    spec = expected_text_component_spec(rendered_text)
    expected_outer_cc = int(spec["expected_outer_cc"])
    expected_counter_holes = int(spec["expected_counter_holes"])
    is_cursive_script = bool(
        is_script_bold
        and not banner_uppercase
        and rendered_text != rendered_text.upper()
        and any(ch.islower() for ch in rendered_text)
    )
    eff_expected_outer = (
        _expected_script_word_group_count(rendered_text)
        if is_cursive_script
        else expected_outer_cc
    )
    dot_pairs = list(spec["dot_pairs"])

    parsed_layers = parse_svg_cut_layers_to_polygons(svg_text)
    if not parsed_layers:
        defect = SevereDefect(
            code="SEVERE_MISSING_GLYPH_COMPONENT",
            category="typography",
            target=clean_text,
            message=f"Compiled SVG contains zero cut layers for banner text '{clean_text}'.",
            measured=0.0,
            threshold=float(expected_outer_cc),
        )
        return {
            "applicable": True,
            "passed": False,
            "text_style": text_style or "unknown",
            "text_layer_idx": None,
            "expected_outer_cc": expected_outer_cc,
            "expected_counter_holes": expected_counter_holes,
            "mask_outer_cc": expected_mask_outer_cc,
            "svg_outer_cc": 0,
            "mask_holes": expected_mask_holes,
            "svg_holes": 0,
            "severe_defects": [defect.to_dict()],
        }

    if text_layer_idx is not None and 0 <= int(text_layer_idx) < len(parsed_layers):
        t_idx = int(text_layer_idx)
    else:
        t_idx = _detect_text_layer_idx(parsed_layers, w_mm, h_mm)
        if t_idx is None:
            t_idx = len(parsed_layers) - 1

    svg_layer = parsed_layers[t_idx]
    svg_outer_cc = int(svg_layer["outer_count"])
    svg_real_holes = int(svg_layer["hole_count"])
    eff_explicit_style = text_style
    if eff_explicit_style is None and norm_lettering_mode == "applique_letters":
        eff_explicit_style = "loose_letters"
    resolved_style = _resolve_text_layer_style(svg_layer, explicit_style=eff_explicit_style)

    mask_outer_cc: Optional[int] = None
    mask_real_holes: Optional[int] = None
    if masks and 0 <= t_idx < len(masks) and masks[t_idx] is not None:
        m_arr = np.asarray(masks[t_idx])
        if m_arr.ndim >= 2:
            mask_outer_cc, mask_real_holes = _count_mask_outer_and_hole_cc(m_arr, w_mm, h_mm)
    if expected_mask_outer_cc is not None:
        mask_outer_cc = int(expected_mask_outer_cc)
    if expected_mask_holes is not None:
        mask_real_holes = int(expected_mask_holes)

    defects: List[SevereDefect] = []
    backing_contrast_de: Optional[float] = None

    if resolved_style == "stencil_cutout":
        # --- Single-Piece Inverted Stencil-Window Plaque Mode ---
        # 1. Single-piece guarantee (ZERO detached counter islands or stray loose bits)
        if svg_outer_cc != 1:
            detail = (
                f"detached counter islands or loose bits ({svg_outer_cc} pieces; expected 1)"
                if svg_outer_cc > 1
                else "missing stencil plaque face sheet (0 outer pieces)"
            )
            defects.append(
                SevereDefect(
                    code="SEVERE_TYPOGRAPHY_LOOSE_BITS" if svg_outer_cc > 1 else "SEVERE_MISSING_GLYPH_COMPONENT",
                    category="typography",
                    target=clean_text,
                    layer_idx=t_idx,
                    measured=float(svg_outer_cc),
                    threshold=1.0,
                    message=(
                        f"Single-piece stencil plaque on layer {t_idx} ({svg_layer['layer_id']}) "
                        f"for '{clean_text}' failed single-piece invariant: {detail}."
                    ),
                )
            )
        if mask_outer_cc is not None and mask_outer_cc != 1:
            defects.append(
                SevereDefect(
                    code="SEVERE_TYPOGRAPHY_LOOSE_BITS" if mask_outer_cc > 1 else "SEVERE_MISSING_GLYPH_COMPONENT",
                    category="typography",
                    target=f"{clean_text} (mask)",
                    layer_idx=t_idx,
                    measured=float(mask_outer_cc),
                    threshold=1.0,
                    message=(
                        f"Raster stencil plaque mask on layer {t_idx} has {mask_outer_cc} outer pieces "
                        f"for '{clean_text}' (expected 1 single piece with zero loose bits)."
                    ),
                )
            )

        # 2. Explicit punctuation dot / tittle aperture spatial pairing on interior hole_polys
        check_dot_pairs = [dp for dp in dot_pairs if str(dp.get("char")) not in ("i", "j")] if is_cursive_script else dot_pairs
        matched_dots, missing_dots = _verify_punctuation_dot_pairs(
            svg_layer["hole_polys"],
            check_dot_pairs,
            min_dot_area_mm2=STENCIL_MIN_DOT_APERTURE_AREA_MM2,
            min_dot_diam_mm=STENCIL_MIN_DOT_APERTURE_DIAM_MM,
            min_gap_mm=STENCIL_MIN_WEB_GAP_MM,
        )
        if is_cursive_script:
            m_ij, miss_ij = _verify_script_ij_tittles(
                svg_layer["hole_polys"],
                rendered_text,
                min_dot_area_mm2=STENCIL_MIN_DOT_APERTURE_AREA_MM2,
                min_dot_diam_mm=STENCIL_MIN_DOT_APERTURE_DIAM_MM,
            )
            matched_dots.extend(m_ij)
            missing_dots.extend(miss_ij)
        for md in missing_dots:
            ch = md["char"]
            rel = md["relation"]
            defects.append(
                SevereDefect(
                    code="SEVERE_MISSING_GLYPH_COMPONENT",
                    category="typography",
                    target=f"{clean_text} ('{ch}')",
                    layer_idx=t_idx,
                    measured=float(len(matched_dots)),
                    threshold=float(len(dot_pairs)),
                    message=(
                        f"Missing stencil dot/tittle aperture for '{ch}' in '{clean_text}' on layer {t_idx} "
                        f"({svg_layer['layer_id']}): no valid '{rel}' aperture pair found "
                        f"(min gap={STENCIL_MIN_WEB_GAP_MM:.2f} mm, min area={STENCIL_MIN_DOT_APERTURE_AREA_MM2:.2f} mm², "
                        f"min diam={STENCIL_MIN_DOT_APERTURE_DIAM_MM:.2f} mm)."
                    ),
                )
            )

        # 3. Stencil aperture count parity (every letter/script-word & punctuation dot must be a distinct interior cutout)
        svg_short_expected = svg_real_holes < eff_expected_outer
        svg_short_mask = (mask_real_holes is not None) and (svg_real_holes < mask_real_holes)
        if svg_short_expected or svg_short_mask:
            req_ap = max(eff_expected_outer, mask_real_holes or 0)
            code = "SEVERE_MISSING_GLYPH_COMPONENT" if missing_dots else "SEVERE_GLYPH_FUSION"
            defects.append(
                SevereDefect(
                    code=code,
                    category="typography",
                    target=clean_text,
                    layer_idx=t_idx,
                    measured=float(svg_real_holes),
                    threshold=float(req_ap),
                    message=(
                        f"Stencil text plaque on layer {t_idx} ({svg_layer['layer_id']}) has "
                        f"{svg_real_holes}/{eff_expected_outer} glyph cutout apertures for '{clean_text}'"
                        + (f" (mask had {mask_real_holes})" if mask_real_holes is not None else "")
                        + "."
                    ),
                )
            )
        if mask_real_holes is not None and mask_real_holes < eff_expected_outer:
            code = "SEVERE_MISSING_GLYPH_COMPONENT" if dot_pairs else "SEVERE_GLYPH_FUSION"
            defects.append(
                SevereDefect(
                    code=code,
                    category="typography",
                    target=f"{clean_text} (mask)",
                    layer_idx=t_idx,
                    measured=float(mask_real_holes),
                    threshold=float(eff_expected_outer),
                    message=(
                        f"Raster stencil plaque mask on layer {t_idx} has {mask_real_holes}/{eff_expected_outer} "
                        f"glyph cutout apertures for '{clean_text}'."
                    ),
                )
            )

        # 4. Crisp CIELAB backing contrast check against solid dark sheet directly underneath (layer_idx - 1)
        if t_idx > 0:
            fg_hex = str(svg_layer.get("fill_hex") or "")
            bg_hex = str(parsed_layers[t_idx - 1].get("fill_hex") or "")
            if fg_hex and bg_hex:
                backing_contrast_de = float(np.linalg.norm(_hex_to_cielab(fg_hex) - _hex_to_cielab(bg_hex)))
                if backing_contrast_de < STENCIL_MIN_BACKING_CONTRAST_DE:
                    defects.append(
                        SevereDefect(
                            code="SEVERE_HERO_LOW_CONTRAST",
                            category="typography",
                            target=f"{clean_text} (stencil contrast)",
                            layer_idx=t_idx,
                            measured=round(backing_contrast_de, 2),
                            threshold=STENCIL_MIN_BACKING_CONTRAST_DE,
                            message=(
                                f"Stencil plaque face {fg_hex} lacks crisp contrast against backing {bg_hex} "
                                f"on layer {t_idx - 1}: ΔE={backing_contrast_de:.1f} "
                                f"(< {STENCIL_MIN_BACKING_CONTRAST_DE:.1f})."
                            ),
                        )
                    )

        return {
            "applicable": True,
            "passed": len(defects) == 0,
            "text_style": resolved_style,
            "font_style": norm_font_style,
            "lettering_mode": norm_lettering_mode,
            "text_layer_idx": t_idx,
            "text_layer_id": svg_layer["layer_id"],
            "expected_outer_cc": eff_expected_outer,
            "expected_counter_holes": expected_counter_holes,
            "mask_outer_cc": mask_outer_cc,
            "svg_outer_cc": svg_outer_cc,
            "mask_holes": mask_real_holes,
            "svg_holes": svg_real_holes,
            "backing_contrast_de": round(backing_contrast_de, 2) if backing_contrast_de is not None else None,
            "dot_pairs_matched": matched_dots,
            "dot_pairs_missing": missing_dots,
            "severe_defects": [d.to_dict() for d in defects],
        }

    # --- Loose-Letters / Applique-Letters Plaque Mode ---
    # Check 4: Explicit punctuation dot / tittle spatial pairing
    check_dot_pairs = [dp for dp in dot_pairs if str(dp.get("char")) not in ("i", "j")] if is_cursive_script else dot_pairs
    matched_dots, missing_dots = _verify_punctuation_dot_pairs(svg_layer["outer_polys"], check_dot_pairs)
    if is_cursive_script:
        m_ij, miss_ij = _verify_script_ij_tittles(
            svg_layer["outer_polys"],
            rendered_text,
            min_dot_area_mm2=PUNCTUATION_MIN_DOT_AREA_MM2,
            min_dot_diam_mm=_MIN_DOT_INSCRIBED_DIAM_MM,
        )
        matched_dots.extend(m_ij)
        missing_dots.extend(miss_ij)
    for md in missing_dots:
        ch = md["char"]
        rel = md["relation"]
        defects.append(
            SevereDefect(
                code="SEVERE_MISSING_GLYPH_COMPONENT",
                category="typography",
                target=f"{clean_text} ('{ch}')",
                layer_idx=t_idx,
                measured=float(len(matched_dots)),
                threshold=float(len(dot_pairs)),
                message=(
                    f"Missing dot/tittle for '{ch}' in '{clean_text}' on layer {t_idx} ({svg_layer['layer_id']}): "
                    f"no valid '{rel}' dot pair found (min area={PUNCTUATION_MIN_DOT_AREA_MM2:.2f} mm², "
                    f"min diam={_MIN_DOT_INSCRIBED_DIAM_MM:.2f} mm)."
                ),
            )
        )

    # Check 1: Compiled SVG outer glyph/word component count
    svg_short_expected = svg_outer_cc < eff_expected_outer
    svg_short_mask = (mask_outer_cc is not None) and (svg_outer_cc < mask_outer_cc)
    if svg_short_expected or svg_short_mask:
        req_cc = max(eff_expected_outer, mask_outer_cc or 0)
        code = "SEVERE_MISSING_GLYPH_COMPONENT" if missing_dots else "SEVERE_GLYPH_FUSION"
        defects.append(
            SevereDefect(
                code=code,
                category="typography",
                target=clean_text,
                layer_idx=t_idx,
                measured=float(svg_outer_cc),
                threshold=float(req_cc),
                message=(
                    f"SVG text layer {t_idx} ({svg_layer['layer_id']}) has {svg_outer_cc}/{eff_expected_outer} "
                    f"outer glyph components for '{clean_text}'"
                    + (f" (mask had {mask_outer_cc})" if mask_outer_cc is not None else "")
                    + "."
                ),
            )
        )

    # Check 2: Pre-export mask outer glyph/word component count
    if mask_outer_cc is not None and mask_outer_cc < eff_expected_outer:
        code = "SEVERE_MISSING_GLYPH_COMPONENT" if dot_pairs else "SEVERE_GLYPH_FUSION"
        defects.append(
            SevereDefect(
                code=code,
                category="typography",
                target=f"{clean_text} (mask)",
                layer_idx=t_idx,
                measured=float(mask_outer_cc),
                threshold=float(eff_expected_outer),
                message=(
                    f"Raster text mask on layer {t_idx} has {mask_outer_cc}/{eff_expected_outer} "
                    f"outer glyph components for '{clean_text}'."
                ),
            )
        )

    # Check 3: Counter hole collapse (catches plugged A/B/D/O/P/Q/R/0/4/6/8/9 holes in both mask->SVG and SVG vs text spec)
    hole_drop_vs_mask = (mask_real_holes is not None) and (svg_real_holes < mask_real_holes)
    hole_drop_vs_spec = svg_real_holes < expected_counter_holes
    if hole_drop_vs_mask or hole_drop_vs_spec:
        req_holes = max(expected_counter_holes, mask_real_holes or 0)
        defects.append(
            SevereDefect(
                code="SEVERE_GLYPH_COUNTER_COLLAPSE",
                category="typography",
                target=clean_text,
                layer_idx=t_idx,
                measured=float(svg_real_holes),
                threshold=float(req_holes),
                message=(
                    f"Collapsed glyph counter holes on layer {t_idx} ({svg_layer['layer_id']}) for '{clean_text}': "
                    f"SVG has {svg_real_holes} holes vs expected {expected_counter_holes}"
                    + (f" (mask had {mask_real_holes})" if mask_real_holes is not None else "")
                    + "."
                ),
            )
        )

    return {
        "applicable": True,
        "passed": len(defects) == 0,
        "text_style": resolved_style,
        "font_style": norm_font_style,
        "lettering_mode": norm_lettering_mode,
        "text_layer_idx": t_idx,
        "text_layer_id": svg_layer["layer_id"],
        "expected_outer_cc": eff_expected_outer,
        "expected_counter_holes": expected_counter_holes,
        "mask_outer_cc": mask_outer_cc,
        "svg_outer_cc": svg_outer_cc,
        "mask_holes": mask_real_holes,
        "svg_holes": svg_real_holes,
        "backing_contrast_de": None,
        "dot_pairs_matched": matched_dots,
        "dot_pairs_missing": missing_dots,
        "severe_defects": [d.to_dict() for d in defects],
    }


# ---------------------------------------------------------------------------
# Public Hero Object Guarantee Auditor
# ---------------------------------------------------------------------------

_ARCH_FRAMING_SURROUND_RE = re.compile(
    r"\b(archway|stone\s+arch|arch\s+surround|arch\s+frame|portal|facade|colonnade|colonade|outer\s+wall|stone\s+frame|masonry\s+arch)\b",
    re.IGNORECASE,
)
_FOCAL_SUBJECT_IN_ARCH_RE = re.compile(
    r"\b(rose\s+window|lantern|stained\s+glass|cabin|cottage|stag|deer|bauble|ornament|wreath|bell|candle|angel|snowman|santa)\b",
    re.IGNORECASE,
)


def _should_skip_backdrop_hero(hero: Dict[str, Any]) -> bool:
    """Skip backdrop/sky/celestial cutouts, full-canvas framing surrounds, and anonymous K-means slices; never skip named foreground heroes."""
    name = str(hero.get("name") or hero.get("role") or "").strip()
    norm_name = re.sub(r"[_\-]+", " ", name)
    if _ARCH_FRAMING_SURROUND_RE.search(norm_name) and not _FOCAL_SUBJECT_IN_ARCH_RE.search(norm_name):
        bb1000 = hero.get("bbox_1000")
        if isinstance(bb1000, (list, tuple)) and len(bb1000) == 4:
            try:
                b0, b1, b2, b3 = [float(v) for v in bb1000]
                if abs(b2 - b0) * abs(b3 - b1) >= 500_000.0:
                    return True
            except (TypeError, ValueError):
                pass
        hm = hero.get("mask")
        if isinstance(hm, np.ndarray) and hm.ndim == 2 and hm.size > 0 and np.any(hm):
            ys_m, xs_m = np.where(hm > 0)
            span_frac = float((int(ys_m.max()) - int(ys_m.min()) + 1) * (int(xs_m.max()) - int(xs_m.min()) + 1)) / float(max(1, hm.size))
            if span_frac >= 0.50:
                return True
        bb_px = hero.get("bbox_px")
        if isinstance(bb_px, (list, tuple)) and len(bb_px) == 4:
            try:
                p0, p1, p2, p3 = [float(v) for v in bb_px]
                if abs(p2 - p0) * abs(p3 - p1) >= 400_000.0:
                    return True
            except (TypeError, ValueError):
                pass
    if _SOLID_FG_HERO_RE.search(norm_name):
        return False
    if _GENERIC_PLANE_SLICE_RE.fullmatch(name):
        return True
    role = str(hero.get("role") or "").strip().lower()
    raw_z = hero.get("target_z_idx")
    is_low_z = (raw_z is not None) and (int(raw_z) <= 1)
    if bool(hero.get("is_backdrop")) or role in ("backdrop", "sky", "celestial", "frame", "border", "background"):
        return True
    norm_toks = set(norm_name.lower().split())
    if _CELESTIAL_BACKDROP_RE.search(norm_name) and (
        raw_z is None
        or is_low_z
        or bool(norm_toks & {"moon", "crescent", "aurora", "sky", "backdrop", "horizon", "starlight"})
    ):
        return True
    return False


def _merge_hero_declarations(
    focal_heroes: Optional[List[Dict[str, Any]]],
    adaptation_plan: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge and deduplicate hero declarations from explicit focal_heroes and adaptation_plan."""
    raw_list: List[Dict[str, Any]] = []
    if focal_heroes:
        raw_list.extend(h for h in focal_heroes if isinstance(h, dict))
    if isinstance(adaptation_plan, dict):
        for container in (adaptation_plan, adaptation_plan.get("raw_plan")):
            if isinstance(container, dict) and isinstance(container.get("focal_heroes"), list):
                raw_list.extend(h for h in container["focal_heroes"] if isinstance(h, dict))

    by_key: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for hr in raw_list:
        if _should_skip_backdrop_hero(hr):
            continue
        name = str(hr.get("name") or hr.get("role") or "").strip()
        if not name:
            continue
        key = re.sub(r"[\s_-]+", "_", name.lower())
        if key not in by_key:
            by_key[key] = dict(hr)
            order.append(key)
        else:
            existing = by_key[key]
            # Merge missing geometry fields without clobbering richer mask/bbox fields
            for field_k in ("mask", "bbox_1000", "bbox_px", "target_z_idx", "swatch_hex"):
                if existing.get(field_k) is None and hr.get(field_k) is not None:
                    existing[field_k] = hr[field_k]

    # When resuming from `layers` (no in-memory peeler masks), recover severely cropped/undersized
    # pre-peeler Director bboxes (e.g. half-clipped heroes after aperture_inset_applied) from
    # peeler_meta.hero_summaries without perturbing well-aligned Director bboxes.
    if isinstance(adaptation_plan, dict):
        pm = adaptation_plan.get("peeler_meta")
        pm_summaries = pm.get("hero_summaries") if isinstance(pm, dict) else None
        if isinstance(pm_summaries, list):
            for pm_h in pm_summaries:
                if not isinstance(pm_h, dict):
                    continue
                pm_name = str(pm_h.get("name") or pm_h.get("role") or "").strip()
                pm_bb = pm_h.get("bbox_1000")
                if not pm_name or not (isinstance(pm_bb, (list, tuple)) and len(pm_bb) == 4):
                    continue
                pm_key = re.sub(r"[\s_-]+", "_", pm_name.lower())
                if pm_key not in by_key or by_key[pm_key].get("mask") is not None:
                    continue
                cur_h = by_key[pm_key]
                cur_bb = cur_h.get("bbox_1000")
                replace_bb = not (isinstance(cur_bb, (list, tuple)) and len(cur_bb) == 4)
                if not replace_bb:
                    ay0, ax0, ay1, ax1 = [float(v) for v in cur_bb]
                    by0, bx0, by1, bx1 = [float(v) for v in pm_bb]
                    aa = max(0.0, ay1 - ay0) * max(0.0, ax1 - ax0)
                    ba = max(1e-6, max(0.0, by1 - by0) * max(0.0, bx1 - bx0))
                    inter = max(0.0, min(ay1, by1) - max(ay0, by0)) * max(0.0, min(ax1, bx1) - max(ax0, bx0))
                    iou = inter / max(1e-6, aa + ba - inter)
                    area_ratio = aa / ba
                    if (
                        (area_ratio < 0.45 and iou < 0.35)
                        or (area_ratio > 1.55 and iou < 0.55)
                        or (
                            bool(cur_h.get("aperture_inset_applied"))
                            and (area_ratio < 0.55 or area_ratio > 1.45)
                            and iou < 0.55
                        )
                    ):
                        replace_bb = True
                if replace_bb:
                    cur_h["bbox_1000"] = list(pm_bb)
                    if cur_h.get("target_z_idx") is None and pm_h.get("target_z_idx") is not None:
                        cur_h["target_z_idx"] = pm_h.get("target_z_idx")
    return [by_key[k] for k in order]


def _extract_plan_z_planes(adaptation_plan: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Extract ordered z_planes / layer_roles dicts from an AdaptationPlan or raw plan dict."""
    if not isinstance(adaptation_plan, dict):
        return []
    for key in ("layer_roles", "z_planes"):
        val = adaptation_plan.get(key)
        if isinstance(val, list) and val:
            return [dict(p) for p in val if isinstance(p, dict)]
    raw = adaptation_plan.get("raw_plan")
    if isinstance(raw, dict):
        for key in ("z_planes", "layer_roles"):
            val = raw.get(key)
            if isinstance(val, list) and val:
                return [dict(p) for p in val if isinstance(p, dict)]
    return []


def _find_banner_layer_indices(
    parsed_layers: Sequence[Dict[str, Any]],
    frame_set: set[int],
    w_mm: float,
    h_mm: float,
) -> set[int]:
    """Identify greeting-plaque + text layers (both stencil-window plaques and loose letters)."""
    banner_set: set[int] = set()
    non_frame = [i for i in range(len(parsed_layers)) if i not in frame_set]
    for idx in reversed(non_frame):
        if idx <= 0 or (idx - 1) in frame_set:
            continue
        # 1. Single-piece stencil-window plaque seated atop solid dark backing
        if _is_stencil_plaque_pair(parsed_layers[idx], parsed_layers[idx - 1], w_mm, h_mm):
            banner_set.add(idx)
            banner_set.add(idx - 1)
            break
        # 2. Legacy loose-letter banner seated atop solid horizontal greeting plaque
        lid = str(parsed_layers[idx].get("layer_id") or "")
        is_explicit_txt = _EXPLICIT_TEXT_ID_RE.search(lid) is not None
        n_outers = int(parsed_layers[idx].get("outer_count", 0))
        is_candidate_letters = (
            (is_explicit_txt or (_FLAT_GLUE_ID_RE.search(lid) is not None and n_outers >= 4))
            and n_outers >= 2
        )
        if not is_candidate_letters:
            continue
        plaque_layer = parsed_layers[idx - 1]
        if not _layer_fits_inside_plaque(parsed_layers[idx], plaque_layer, w_mm, h_mm):
            continue
        if not is_explicit_txt:
            if int(plaque_layer.get("hole_count", 0)) > 0:
                continue
            ppoly = plaque_layer["outer_polys"][0]
            px0, py0, px1, py1 = ppoly.bounds
            pbw, pbh = float(px1 - px0), float(py1 - py0)
            if pbh <= 1e-3 or (pbw / pbh) < 1.8:
                continue
            if float(ppoly.area) / max(1e-3, pbw * pbh) < 0.72:
                continue
        banner_set.add(idx)
        banner_set.add(idx - 1)
        break
    return banner_set


def _estimate_global_backdrop_lab(adapted_lab: np.ndarray, active_mask: np.ndarray) -> np.ndarray:
    """Estimate the dominant canvas backdrop CIELAB color from outer margin and lower serene zone pixels."""
    h, w = adapted_lab.shape[:2]
    ring = np.zeros((h, w), dtype=bool)
    bw = max(2, int(round(0.06 * min(h, w))))
    ring[:bw, :] = True
    ring[-bw:, :] = True
    ring[:, :bw] = True
    ring[:, -bw:] = True
    sample_mask = ring & active_mask
    if int(sample_mask.sum()) < 32:
        sample_mask = active_mask
    if int(sample_mask.sum()) < 16:
        return np.median(adapted_lab.reshape(-1, 3), axis=0).astype(np.float32)

    # Quantize Lab in 8-unit bins to pick dominant mode rather than an average across foreground clutter
    pts = adapted_lab[sample_mask]
    q = np.round(pts / 8.0).astype(np.int32)
    keys = (q[:, 0] + 20) * 10000 + (q[:, 1] + 20) * 100 + (q[:, 2] + 20)
    uniq, cnts = np.unique(keys, return_counts=True)
    dom_key = uniq[int(np.argmax(cnts))]
    return np.median(pts[keys == dom_key], axis=0).astype(np.float32)


def _align_adapted_to_svg(
    adapted_rgb: np.ndarray,
    svg_masks: Sequence[np.ndarray],
    banner_set: set[int],
    frame_set: set[int],
    mode: str,
    *,
    w_mm: float = 0.0,
    h_mm: float = 0.0,
    ppm: float = 8.0,
    svg_hexes: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Tuple[float, float, float, float]]:
    """Align `adapted_rgb` to SVG `(H, W)` canvas; returns `(aligned_rgb, (ox, sx, oy, sy))` normalized affine."""
    h, w = svg_masks[0].shape[:2]
    ah, aw = adapted_rgb.shape[:2]
    src_ar = float(aw) / max(1.0, float(ah))
    dst_ar = float(w) / max(1.0, float(h))

    # Framed shadowbox / photo_shadowbox inset adapted_rgb inside pad_mm = min(5.0, 0.15 * min(w_mm, h_mm))
    norm_mode = str(mode or "").strip().lower()
    if norm_mode in ("shadowbox_framed", "photo_shadowbox") and frame_set and w_mm > 0.0 and h_mm > 0.0:
        pad_mm = min(5.0, 0.15 * min(float(w_mm), float(h_mm)))
        pad_px = max(4, int(round(pad_mm * float(ppm))))
        iw = w - 2 * pad_px
        ih = h - 2 * pad_px
        if iw >= 16 and ih >= 16:
            inner = cv2.resize(adapted_rgb, (iw, ih), interpolation=cv2.INTER_AREA)
            aligned = cv2.copyMakeBorder(inner, pad_px, pad_px, pad_px, pad_px, cv2.BORDER_REPLICATE)
            return aligned, (float(pad_px) / float(w), float(iw) / float(w), float(pad_px) / float(h), float(ih) / float(h))

    if norm_mode not in ("diecut_cake_topper", "diecut_ornament"):
        aligned = cv2.resize(adapted_rgb, (w, h), interpolation=cv2.INTER_AREA)
        return aligned, (0.0, 1.0, 0.0, 1.0)

    # Die-cut canvas (with cropped outer margins and/or bottom banner extension): align adapted foreground to SVG artwork
    ad_lab = _rgb_array_to_cielab(adapted_rgb)
    border_bg = _estimate_global_backdrop_lab(ad_lab, np.ones((ah, aw), dtype=bool))
    ad_fg = np.linalg.norm(ad_lab - border_bg, axis=-1) >= 16.0
    int_idxs = [i for i in range(1, len(svg_masks)) if i not in banner_set and i not in frame_set]
    if not int_idxs:
        int_idxs = [0]
    svg_fg = np.zeros((h, w), dtype=bool)
    for i in int_idxs:
        svg_fg |= (svg_masks[i] > 0)
    b_y0_clip: Optional[int] = None
    if banner_set:
        b_mask = np.zeros((h, w), dtype=bool)
        for bi in banner_set:
            if 0 <= bi < len(svg_masks):
                b_mask |= (svg_masks[bi] > 0)
        if b_mask.any():
            b_y0 = int(np.where(b_mask)[0].min())
            if b_y0 >= int(round(0.55 * float(h))):
                b_y0_clip = b_y0
                svg_fg_above = svg_fg.copy()
                svg_fg_above[b_y0:, :] = False
                if int(svg_fg_above.sum()) >= 64:
                    svg_fg = svg_fg_above

    if int(ad_fg.sum()) < 64 or int(svg_fg.sum()) < 64:
        aligned = cv2.resize(adapted_rgb, (w, h), interpolation=cv2.INTER_AREA)
        return aligned, (0.0, 1.0, 0.0, 1.0)

    ay_raw, ax_raw = np.nonzero(ad_fg)
    ad_has_margin = bool(
        int(ax_raw.min()) > int(round(0.04 * aw))
        or int(aw - 1 - ax_raw.max()) > int(round(0.04 * aw))
        or int(ay_raw.min()) > int(round(0.04 * ah))
        or int(ah - 1 - ay_raw.max()) > int(round(0.04 * ah))
    )
    if (not banner_set) and abs(src_ar - dst_ar) <= 0.14 and (not ad_has_margin):
        aligned = cv2.resize(adapted_rgb, (w, h), interpolation=cv2.INTER_AREA)
        return aligned, (0.0, 1.0, 0.0, 1.0)

    # Prefer shared interior non-background layers so L00 base/banner extensions never skew scale/shift
    ad_align = ad_fg
    svg_align = svg_fg
    if svg_hexes is not None and len(svg_hexes) == len(svg_masks):
        ad_match = np.zeros((ah, aw), dtype=bool)
        svg_match = np.zeros((h, w), dtype=bool)
        for z_i in int_idxs:
            try:
                zl = _hex_to_cielab(svg_hexes[z_i])
            except ValueError:
                continue
            if float(np.linalg.norm(zl - border_bg)) < 16.0:
                continue
            sm = svg_masks[z_i] > 0
            if b_y0_clip is not None:
                sm_c = sm.copy()
                sm_c[b_y0_clip:, :] = False
                if int(sm_c.sum()) >= 64:
                    sm = sm_c
            am = np.linalg.norm(ad_lab - zl, axis=-1) < 16.0
            if int(am.sum()) >= 64 and int(sm.sum()) >= 64:
                ad_match |= am
                svg_match |= sm
        if int(ad_match.sum()) >= 64 and int(svg_match.sum()) >= 64:
            ad_align = ad_match
            svg_align = svg_match

    ay, ax = np.nonzero(ad_align)
    sy_i, sx_i = np.nonzero(svg_align)
    ax0, ax1 = int(ax.min()), int(ax.max()) + 1
    ay0, ay1 = int(ay.min()), int(ay.max()) + 1
    sx0, sx1 = int(sx_i.min()), int(sx_i.max()) + 1
    sy0, sy1 = int(sy_i.min()), int(sy_i.max()) + 1

    # Estimate uniform-ish affine scale from adapted fg -> svg fg (center-anchored)
    scale_x = float(sx1 - sx0) / max(1.0, float(ax1 - ax0))
    scale_y = float(sy1 - sy0) / max(1.0, float(ay1 - ay0))
    scale = 0.5 * (scale_x + scale_y)
    tx = 0.5 * (float(sx0 + sx1) - scale * float(ax0 + ax1))
    ty = 0.5 * (float(sy0 + sy1) - scale * float(ay0 + ay1))
    mat_2x3 = np.array([[scale, 0.0, tx], [0.0, scale, ty]], dtype=np.float32)

    border_rgb = tuple(int(v) for v in np.median(adapted_rgb[~ad_fg], axis=0)) if (~ad_fg).any() else (255, 255, 255)
    warped = cv2.warpAffine(
        adapted_rgb,
        mat_2x3,
        (w, h),
        flags=cv2.INTER_AREA,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_rgb,
    )
    ox = tx / float(w)
    sx_n = (scale * float(aw)) / float(w)
    oy = ty / float(h)
    sy_n = (scale * float(ah)) / float(h)
    return warped, (ox, sx_n, oy, sy_n)


def _score_bbox_orientation(
    bb: Sequence[float],
    name: str,
    target_lab: Optional[np.ndarray],
    adapted_lab: np.ndarray,
    global_bg_lab: np.ndarray,
    affine_norm: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Score (xy_score, yx_score) for `[xmin,ymin,xmax,ymax]` vs `[ymin,xmin,ymax,xmax]` bbox_1000 convention."""
    h, w = adapted_lab.shape[:2]
    ox, sx, oy, sy = affine_norm
    a, b, c, d = [float(v) / 1000.0 for v in bb[:4]]
    name_l = name.lower()

    def _eval(nx0: float, ny0: float, nx1: float, ny1: float) -> float:
        if nx1 <= nx0 + 0.02 or ny1 <= ny0 + 0.02:
            return -10.0
        px0 = max(0, min(w - 1, int(round((ox + sx * nx0) * w))))
        px1 = max(px0 + 1, min(w, int(round((ox + sx * nx1) * w))))
        py0 = max(0, min(h - 1, int(round((oy + sy * ny0) * h))))
        py1 = max(py0 + 1, min(h, int(round((oy + sy * ny1) * h))))
        if (px1 - px0) < 4 or (py1 - py0) < 4:
            return -10.0

        score = 0.0
        cx = 0.5 * (nx0 + nx1)
        cy = 0.5 * (ny0 + ny1)
        if re.search(r"\bleft\b", name_l):
            score += 2.5 if cx < 0.45 else (-2.5 if cx > 0.55 else -0.5)
        if re.search(r"\bright\b", name_l):
            score += 2.5 if cx > 0.55 else (-2.5 if cx < 0.45 else -0.5)
        if re.search(r"\b(top|upper)\b", name_l):
            score += 1.5 if cy < 0.45 else (-1.5 if cy > 0.55 else 0.0)
        if re.search(r"\b(bottom|lower)\b", name_l):
            score += 1.5 if cy > 0.55 else (-1.5 if cy < 0.45 else 0.0)
        if re.search(r"\b(center|middle)\b", name_l):
            score += 1.0 if (0.30 <= cx <= 0.70) else -1.0

        roi = adapted_lab[py0:py1, px0:px1]
        fg_frac = float((np.linalg.norm(roi - global_bg_lab, axis=-1) >= 18.0).mean())
        score += 1.8 * fg_frac
        if target_lab is not None:
            match_frac = float((np.linalg.norm(roi - target_lab, axis=-1) <= 24.0).mean())
            score += 2.2 * match_frac
        return score

    return _eval(a, b, c, d), _eval(b, a, d, c)


def _resolve_hero_bbox_px(
    hero: Dict[str, Any],
    use_xy_order: bool,
    w: int,
    h: int,
    affine_norm: Tuple[float, float, float, float],
) -> Optional[Tuple[int, int, int, int]]:
    """Convert hero `bbox_1000` or `bbox_px` into clamped `(x0, y0, x1, y1)` pixels on `(w, h)`."""
    ox, sx, oy, sy = affine_norm
    bb1000 = hero.get("bbox_1000")
    if isinstance(bb1000, (list, tuple)) and len(bb1000) == 4:
        a, b, c, d = [float(v) / 1000.0 for v in bb1000]
        nx0, ny0, nx1, ny1 = (a, b, c, d) if use_xy_order else (b, a, d, c)
        x0 = max(0, min(w - 1, int(round((ox + sx * nx0) * w))))
        x1 = max(x0 + 1, min(w, int(round((ox + sx * nx1) * w))))
        y0 = max(0, min(h - 1, int(round((oy + sy * ny0) * h))))
        y1 = max(y0 + 1, min(h, int(round((oy + sy * ny1) * h))))
        return (x0, y0, x1, y1) if (x1 - x0 >= 4 and y1 - y0 >= 4) else None

    bb_px = hero.get("bbox_px")
    if isinstance(bb_px, (list, tuple)) and len(bb_px) == 4:
        x0, y0, x1, y1 = [int(round(float(v))) for v in bb_px]
        x0 = max(0, min(w - 1, x0))
        x1 = max(x0 + 1, min(w, x1))
        y0 = max(0, min(h - 1, y0))
        y1 = max(y0 + 1, min(h, y1))
        return (x0, y0, x1, y1) if (x1 - x0 >= 4 and y1 - y0 >= 4) else None
    return None


def _build_intended_hero_mask(
    hero: Dict[str, Any],
    bbox_px: Optional[Tuple[int, int, int, int]],
    adapted_lab: np.ndarray,
    global_bg_lab: np.ndarray,
    target_lab: Optional[np.ndarray],
    bezel_mask: np.ndarray,
    ppm: float,
    is_plural: bool,
    affine_norm: Tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0),
) -> np.ndarray:
    """Extract clean intended foreground silhouette `M_intended` for a hero inside its bbox or explicit mask."""
    h, w = adapted_lab.shape[:2]
    if hero.get("mask") is not None:
        raw_m = np.asarray(hero["mask"])
        if raw_m.ndim >= 2 and raw_m.size > 0:
            ox, sx, oy, sy = affine_norm
            x0_a = max(0, min(w - 1, int(round(ox * w))))
            y0_a = max(0, min(h - 1, int(round(oy * h))))
            x1_a = max(x0_a + 1, min(w, int(round((ox + sx) * w))))
            y1_a = max(y0_a + 1, min(h, int(round((oy + sy) * h))))
            out_m = np.zeros((h, w), dtype=bool)
            out_m[y0_a:y1_a, x0_a:x1_a] = (
                cv2.resize((raw_m > 0).astype(np.uint8), (x1_a - x0_a, y1_a - y0_a), interpolation=cv2.INTER_NEAREST) > 0
            )
            return out_m

    m_int = np.zeros((h, w), dtype=bool)
    if bbox_px is None:
        return m_int
    x0, y0, x1, y1 = bbox_px

    # Collect dominant backdrop swatch(es) from a 4 mm exterior ring around the hero bbox
    pad = max(4, int(round(4.0 * ppm)))
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(w, x1 + pad), min(h, y1 + pad)
    ring_mask = np.zeros((h, w), dtype=bool)
    ring_mask[ry0:ry1, rx0:rx1] = True
    ring_mask[y0:y1, x0:x1] = False
    ring_mask &= ~bezel_mask

    bg_labs: List[np.ndarray] = []
    if int(ring_mask.sum()) >= 32:
        pts = adapted_lab[ring_mask]
        q = np.round(pts / 8.0).astype(np.int32)
        keys = (q[:, 0] + 20) * 10000 + (q[:, 1] + 20) * 100 + (q[:, 2] + 20)
        uniq, cnts = np.unique(keys, return_counts=True)
        order = np.argsort(-cnts)
        ring_total = float(len(pts))
        # Merge nearby ring clusters and keep up to 2 dominant exterior backdrop colors (>= 22% ring share)
        # that do not match the hero's own declared target swatch.
        clusters: List[Tuple[np.ndarray, int]] = []
        for u_i in order:
            c_lab = np.median(pts[keys == uniq[u_i]], axis=0).astype(np.float32)
            merged = False
            for c_idx, (ex_lab, ex_cnt) in enumerate(clusters):
                if float(np.linalg.norm(c_lab - ex_lab)) <= 16.0:
                    clusters[c_idx] = (ex_lab, ex_cnt + int(cnts[u_i]))
                    merged = True
                    break
            if not merged:
                clusters.append((c_lab, int(cnts[u_i])))
        clusters.sort(key=lambda item: -item[1])
        for c_lab, c_cnt in clusters[:3]:
            share = float(c_cnt) / ring_total
            if share < 0.22 and bg_labs:
                continue
            if target_lab is not None and float(np.linalg.norm(c_lab - target_lab)) < 16.0:
                continue
            bg_labs.append(c_lab)
            if len(bg_labs) >= 2:
                break
    if not bg_labs:
        bg_labs.append(global_bg_lab)

    roi_lab = adapted_lab[y0:y1, x0:x1]
    fg_roi = np.ones((y1 - y0, x1 - x0), dtype=bool)
    for b_lab in bg_labs:
        fg_roi &= (np.linalg.norm(roi_lab - b_lab, axis=-1) >= 16.0)
    # If excluding 2 ring colors wiped out nearly the whole bbox, relax to primary dominant ring color only
    if float(fg_roi.mean()) < 0.08 and len(bg_labs) > 1:
        fg_roi = np.linalg.norm(roi_lab - bg_labs[0], axis=-1) >= 16.0

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    fg_clean = cv2.morphologyEx(fg_roi.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0

    # Keep significant connected components (suppress stray corner pine needles / ripples / stars at bbox edges)
    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(fg_clean.astype(np.uint8))
    if n_cc <= 1:
        return m_int
    areas = [int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)]
    max_area = max(areas, default=0)
    min_cc_px = max(12, int(round(3.5 * ppm * ppm)))

    roi_h, roi_w = fg_clean.shape
    core_y0, core_y1 = int(0.18 * roi_h), int(0.82 * roi_h)
    core_x0, core_x1 = int(0.18 * roi_w), int(0.82 * roi_w)

    kept_roi = np.zeros_like(fg_clean, dtype=bool)
    for cc_i in range(1, n_cc):
        area = int(stats[cc_i, cv2.CC_STAT_AREA])
        if area < min_cc_px:
            continue
        comp = lbl == cc_i
        if is_plural:
            kept_roi |= comp
        else:
            touches_core = bool(comp[core_y0:core_y1, core_x0:core_x1].any())
            if area >= int(0.15 * max_area) and (touches_core or area == max_area):
                kept_roi |= comp
    if not kept_roi.any() and max_area > 0:
        best_i = 1 + int(np.argmax(areas))
        kept_roi = lbl == best_i

    m_int[y0:y1, x0:x1] = kept_roi
    return m_int


def _refine_open_frame_intended_mask(
    m_int: np.ndarray,
    aligned_adapted_lab: np.ndarray,
    tz: Optional[Any],
    plan_z_lab_map: Dict[int, np.ndarray],
    svg_hexes: Sequence[str],
    frame_set: set[int],
    banner_set: set[int],
    vis_z: np.ndarray,
    frame_bezel_mask: np.ndarray,
    banner_mask: np.ndarray,
    global_bg_lab: np.ndarray,
    kern_collar: np.ndarray,
    n_interior_layers: int,
) -> Tuple[np.ndarray, Optional[int]]:
    """For intentional open-center arch/wreath/ring heroes, isolate the adapted foreground rim inside `m_int`."""
    orig_px = int(m_int.sum())
    if orig_px < 24:
        return m_int, None

    ref_labs: Dict[int, np.ndarray] = dict(plan_z_lab_map)
    for z, hx in enumerate(svg_hexes):
        if z not in ref_labs and z not in frame_set and z not in banner_set:
            ref_labs[int(z)] = _hex_to_cielab(hx)

    n_svg = max(1, len(svg_hexes))
    tz_int = max(1, min(n_svg - 1, int(tz))) if tz is not None else min(n_svg - 1, 2)
    fg_thresh_z = max(2, tz_int - 1) if n_interior_layers >= 4 else max(1, tz_int)
    fg_thresh_z = min(fg_thresh_z, n_svg - 1)

    dil_col = cv2.dilate(m_int.astype(np.uint8), kern_collar) > 0
    col_ext = dil_col & (~m_int) & (~frame_bezel_mask) & (~banner_mask) & (vis_z >= 0)
    eff_fg_thresh = fg_thresh_z
    if (
        tz is not None
        and tz_int in ref_labs
        and (tz_int - 1) >= eff_fg_thresh
        and int(col_ext.sum()) >= 16
        and float((vis_z[col_ext] == (tz_int - 1)).mean()) >= 0.22
    ):
        eff_fg_thresh = tz_int

    rim_cand: Optional[np.ndarray] = None
    if ref_labs and any(j >= eff_fg_thresh for j in ref_labs):
        p_ids = sorted(ref_labs.keys())
        p_stack = np.stack([ref_labs[j] for j in p_ids], axis=0)
        pts = aligned_adapted_lab[m_int]
        dists = np.linalg.norm(pts[:, None, :] - p_stack[None, :, :], axis=2)
        min_idx = np.argmin(dists, axis=1)
        min_de = dists[np.arange(len(pts)), min_idx]
        p_arr = np.asarray(p_ids, dtype=np.int32)
        nearest_z = p_arr[min_idx]
        has_fg_white = any(
            float(ref_labs[j][0]) >= 90.0 and (abs(float(ref_labs[j][1])) + abs(float(ref_labs[j][2]))) <= 10.0
            for j in p_ids
            if j >= eff_fg_thresh
        )
        is_white_void = (
            (pts[:, 0] >= 94.0)
            & ((np.abs(pts[:, 1]) + np.abs(pts[:, 2])) <= 8.0)
            & (not has_fg_white)
        )
        fg_pts = (nearest_z >= eff_fg_thresh) & (min_de <= 28.0) & (~is_white_void)
        rim_cand = np.zeros(m_int.shape, dtype=bool)
        rim_cand[m_int] = fg_pts
    else:
        pts = aligned_adapted_lab[m_int]
        ref_bg = (
            np.median(aligned_adapted_lab[col_ext], axis=0).astype(np.float32)
            if int(col_ext.sum()) >= 16
            else global_bg_lab
        )
        de_bg = np.linalg.norm(pts - ref_bg[None, :], axis=1)
        is_white_void = (pts[:, 0] >= 94.0) & ((np.abs(pts[:, 1]) + np.abs(pts[:, 2])) <= 8.0)
        fg_pts = (de_bg >= 16.0) & (~is_white_void)
        rim_cand = np.zeros(m_int.shape, dtype=bool)
        rim_cand[m_int] = fg_pts

    rim_px = int(rim_cand.sum()) if rim_cand is not None else 0
    if rim_cand is not None and rim_px >= max(24, int(round(0.08 * float(orig_px)))) and rim_px < int(round(0.90 * float(orig_px))):
        return rim_cand, (eff_fg_thresh if tz is not None else None)
    return m_int, None


def _contour_circ_and_solidity(mask_bool: np.ndarray, ppm: float) -> Tuple[float, float]:
    """Compute staircase-invariant polygonal circularity and solidity of a binary hero silhouette."""
    if not mask_bool.any():
        return 0.0, 0.0
    # Tiny 0.35 mm close removes 1-px raster notches without filling real snowflake spokes
    k_sz = max(3, int(round(0.7 * ppm)) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    smooth = cv2.morphologyEx(mask_bool.astype(np.uint8), cv2.MORPH_CLOSE, kern)
    cnts, _ = cv2.findContours(smooth, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return 0.0, 0.0
    c = max(cnts, key=cv2.contourArea)
    area = float(cv2.contourArea(c))
    if area <= 1e-3:
        return 0.0, 0.0
    eps = max(1.0, 0.35 * float(ppm))
    approx = cv2.approxPolyDP(c, eps, True)
    perim = float(cv2.arcLength(approx, True))
    hull = cv2.convexHull(approx)
    hull_area = float(cv2.contourArea(hull))
    circ = (4.0 * math.pi * area / (perim * perim)) if perim > 1e-6 else 0.0
    sol = (area / hull_area) if hull_area > 1e-6 else 0.0
    return min(1.0, circ), min(1.0, sol)


def _hausdorff_p95_mm(mask_a: np.ndarray, mask_b: np.ndarray, ppm: float) -> float:
    """Compute symmetric 95th-percentile boundary Hausdorff distance in millimeters."""
    if not mask_a.any() or not mask_b.any():
        return 999.0
    k3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    ba = mask_a & (~(cv2.erode(mask_a.astype(np.uint8), k3) > 0))
    bb = mask_b & (~(cv2.erode(mask_b.astype(np.uint8), k3) > 0))
    if not ba.any() or not bb.any():
        return 999.0
    dt_b = cv2.distanceTransform((~bb).astype(np.uint8), cv2.DIST_L2, 5)
    dt_a = cv2.distanceTransform((~ba).astype(np.uint8), cv2.DIST_L2, 5)
    d_ab = float(np.percentile(dt_b[ba], 95))
    d_ba = float(np.percentile(dt_a[bb], 95))
    return max(d_ab, d_ba) / max(1e-6, float(ppm))


def _compute_rim_contrast_de(
    m_visible: np.ndarray,
    c_bg: np.ndarray,
    vis_lab: np.ndarray,
    ppm: float,
) -> Tuple[Optional[float], Optional[float]]:
    """Compare outer 2.0 mm perimeter rim of `m_visible` against adjacent `c_bg` collar in CIE L*a*b*."""
    if int(m_visible.sum()) < 24 or int(c_bg.sum()) < 16:
        return None, None
    k_rim = max(3, int(round(4.0 * ppm)) | 1)
    kern_rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_rim, k_rim))
    eroded = cv2.erode(m_visible.astype(np.uint8), kern_rim) > 0
    rim = m_visible & (~eroded)
    if int(rim.sum()) < 12:
        rim = m_visible

    # Compare every rim pixel to its exact nearest exterior collar pixel via OpenCV label Voronoi transform
    _, labels = cv2.distanceTransformWithLabels(
        (~c_bg).astype(np.uint8),
        cv2.DIST_L2,
        5,
        labelType=cv2.DIST_LABEL_PIXEL,
    )
    bg_ys, bg_xs = np.nonzero(c_bg)
    if len(bg_ys) == 0:
        return None, None
    bg_labs = vis_lab[bg_ys, bg_xs]
    # OpenCV DIST_LABEL_PIXEL assigns 1..N in row-major order of zero pixels (c_bg == True)
    rim_lbls = labels[rim] - 1
    valid_idx = (rim_lbls >= 0) & (rim_lbls < len(bg_labs))
    if not valid_idx.any():
        bg_med = np.median(bg_labs, axis=0)
        rim_de = np.linalg.norm(vis_lab[rim] - bg_med, axis=-1)
    else:
        rim_labs = vis_lab[rim][valid_idx]
        nearest_bg = bg_labs[rim_lbls[valid_idx]]
        rim_de = np.linalg.norm(rim_labs - nearest_bg, axis=-1)

    return float(np.median(rim_de)), float((rim_de < _LOW_CONTRAST_PIXEL_DE).mean())


def _count_major_adapted_swatches(
    adapted_lab_pts: np.ndarray,
    plan_palette_labs: Sequence[np.ndarray],
    local_bg_lab: np.ndarray,
    min_share: float = 0.18,
) -> int:
    """Count distinct non-background major swatches (>= min_share) inside `adapted_rgb` hero pixels."""
    if len(adapted_lab_pts) < 32:
        return 0
    # Subsample deterministically for speed
    step = max(1, len(adapted_lab_pts) // 2500)
    pts = adapted_lab_pts[::step]

    if plan_palette_labs:
        pal = np.stack(plan_palette_labs, axis=0)  # (K, 3)
        dists = np.linalg.norm(pts[:, None, :] - pal[None, :, :], axis=-1)
        nearest = np.argmin(dists, axis=1)
        min_d = dists[np.arange(len(pts)), nearest]
        valid = min_d <= 28.0
        if int(valid.sum()) >= 24:
            counts = np.bincount(nearest[valid], minlength=len(plan_palette_labs))
            total = float(valid.sum())
            major = 0
            for k, cnt in enumerate(counts):
                if float(np.linalg.norm(pal[k] - local_bg_lab)) < 16.0:
                    continue
                if (float(cnt) / total) >= min_share:
                    major += 1
            return major

    # Greedy CIELAB clustering fallback (radius 22 dE)
    q = np.round(pts / 10.0).astype(np.int32)
    keys = (q[:, 0] + 20) * 10000 + (q[:, 1] + 20) * 100 + (q[:, 2] + 20)
    uniq, cnts = np.unique(keys, return_counts=True)
    order = np.argsort(-cnts)
    clusters: List[Tuple[np.ndarray, int]] = []
    for u_i in order:
        center = np.median(pts[keys == uniq[u_i]], axis=0)
        if float(np.linalg.norm(center - local_bg_lab)) < 16.0:
            continue
        merged = False
        for c_idx, (c_lab, c_cnt) in enumerate(clusters):
            if float(np.linalg.norm(center - c_lab)) <= 22.0:
                clusters[c_idx] = (c_lab, c_cnt + int(cnts[u_i]))
                merged = True
                break
        if not merged:
            clusters.append((center, int(cnts[u_i])))
    total = float(sum(c for _, c in clusters))
    if total <= 0.0:
        return 0
    return sum(1 for _, cnt in clusters if (float(cnt) / total) >= min_share)


def _audit_planned_swatch_survival(
    plan_z_planes: Sequence[Dict[str, Any]],
    planned_hexes: Optional[List[str]],
    adapted_lab: Optional[np.ndarray],
    svg_hexes: Sequence[str],
    frame_set: set[int],
    banner_set: set[int],
    bezel_mask: np.ndarray,
    banner_mask: np.ndarray,
) -> List[SevereDefect]:
    """Verify every non-background planned hero swatch covering >=1.5% of interior adapted art survives in SVG."""
    if adapted_lab is None:
        return []
    candidates: List[Tuple[str, str]] = []  # (label, #RRGGBB)
    if plan_z_planes:
        for p in plan_z_planes:
            z_idx = int(p.get("z_idx", -1))
            role = str(p.get("role") or "")
            anchor = str(p.get("anchor_mode") or "").lower()
            hx = str(p.get("swatch_hex") or "").strip()
            if z_idx <= 1 or anchor == "base_full" or _BACKDROP_ROLE_RE.search(role):
                continue
            try:
                nhx = normalize_hex_color(hx)
            except ValueError:
                continue
            label = str(p.get("swatch_name") or role or nhx)
            candidates.append((f"{label} ({nhx})", nhx))
    elif planned_hexes and len(planned_hexes) >= 3:
        for hx in planned_hexes[2:]:
            try:
                nhx = normalize_hex_color(hx)
            except ValueError:
                continue
            candidates.append((nhx, nhx))

    if not candidates:
        return []

    # Build full palette (including backdrop swatches) so pixels snap to their true closest planned swatch
    all_plan_hexes: List[str] = []
    if plan_z_planes:
        for p in plan_z_planes:
            try:
                all_plan_hexes.append(normalize_hex_color(str(p.get("swatch_hex") or "")))
            except ValueError:
                pass
    elif planned_hexes:
        for hx in planned_hexes:
            try:
                all_plan_hexes.append(normalize_hex_color(hx))
            except ValueError:
                pass
    if not all_plan_hexes:
        all_plan_hexes = [hx for _, hx in candidates]

    interior_svg_hexes = [
        hx for i, hx in enumerate(svg_hexes)
        if i not in frame_set and i not in banner_set and hx
    ]
    interior_svg_labs = [_hex_to_cielab(hx) for hx in interior_svg_hexes]

    eval_mask = (~bezel_mask) & (~banner_mask)
    if int(eval_mask.sum()) < 64:
        return []
    pts = adapted_lab[eval_mask]
    step = max(1, len(pts) // 8000)
    pts_sub = pts[::step]
    all_labs = np.stack([_hex_to_cielab(hx) for hx in all_plan_hexes], axis=0)
    dists = np.linalg.norm(pts_sub[:, None, :] - all_labs[None, :, :], axis=-1)
    nearest = np.argmin(dists, axis=1)
    min_d = dists[np.arange(len(pts_sub)), nearest]

    hex_to_idx = {hx: idx for idx, hx in enumerate(all_plan_hexes)}
    total_px = float(len(pts_sub))
    defects: List[SevereDefect] = []
    seen_hex: set[str] = set()

    for label, hx in candidates:
        if hx in seen_hex:
            continue
        seen_hex.add(hx)
        cand_lab = _hex_to_cielab(hx)
        survived = any(
            (shx.upper() == hx.upper()) or (float(np.linalg.norm(cand_lab - slab)) <= 14.0)
            for shx, slab in zip(interior_svg_hexes, interior_svg_labs)
        )
        if survived:
            continue
        p_idx = hex_to_idx.get(hx)
        if p_idx is None:
            continue
        ad_share = float(((nearest == p_idx) & (min_d <= 26.0)).sum()) / total_px
        if ad_share >= 0.015:
            defects.append(
                SevereDefect(
                    code="SEVERE_SWATCH_DROPPED",
                    category="hero_object",
                    target=label,
                    measured=round(ad_share, 4),
                    threshold=0.015,
                    message=(
                        f"Planned hero swatch {label} covered {ad_share:.1%} of interior adapted artwork "
                        f"but has 0 surviving interior SVG layers."
                    ),
                )
            )
    return defects


def _flip_lr_around_cx(mask_bool: np.ndarray, cx: float) -> np.ndarray:
    """Reflect boolean mask horizontally across exact vertical line x = cx."""
    h, w = mask_bool.shape[:2]
    m_aff = np.array([[-1.0, 0.0, 2.0 * float(cx)], [0.0, 1.0, 0.0]], dtype=np.float32)
    warped = cv2.warpAffine(
        mask_bool.astype(np.uint8),
        m_aff,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 0


def _rotate_around_pt(mask_bool: np.ndarray, cx: float, cy: float, angle_deg: float) -> np.ndarray:
    """Rotate boolean mask around exact (cx, cy) by angle_deg."""
    h, w = mask_bool.shape[:2]
    m_rot = cv2.getRotationMatrix2D((float(cx), float(cy)), float(angle_deg), 1.0)
    warped = cv2.warpAffine(
        mask_bool.astype(np.uint8),
        m_rot,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 0


def _classify_motif_symmetry(
    name: str,
    role: str,
    adapted_mask: np.ndarray,
) -> Tuple[str, Optional[float], float, Optional[Tuple[float, float]]]:
    """Classify motif symmetry ('none', 'bilateral', 'rotational') using semantics + raw adapted symmetry IoU >= 0.80."""
    m = np.asarray(adapted_mask, dtype=bool)
    ys, xs = np.where(m)
    if len(ys) < 32:
        return "none", None, 0.0, None
    cx = float(xs.mean())
    cy = float(ys.mean())
    label_txt = re.sub(r"[_\-]+", " ", f"{name or ''} {role or ''}")
    is_geom_kw = bool(_SYMMETRIC_GEOM_HERO_RE.search(label_txt))
    is_org_kw = bool(_ASYMMETRIC_ORGANIC_HERO_RE.search(label_txt))
    if is_org_kw and not is_geom_kw:
        return "none", None, 0.0, (cx, cy)
    if not is_geom_kw:
        return "none", None, 0.0, (cx, cy)

    flipped = _flip_lr_around_cx(m, cx)
    bil_iou = float((m & flipped).sum()) / float(max(1, (m | flipped).sum()))
    rot_scores: List[Tuple[float, float]] = []
    best_rot_angle: Optional[float] = None
    best_rot_iou = 0.0
    for ang in (30.0, 45.0, 60.0, 72.0, 90.0, 120.0):
        rot_m = _rotate_around_pt(m, cx, cy, ang)
        r_iou = float((m & rot_m).sum()) / float(max(1, (m | rot_m).sum()))
        rot_scores.append((ang, r_iou))
        if r_iou > best_rot_iou:
            best_rot_iou = r_iou
            best_rot_angle = ang

    if best_rot_iou >= HERO_ADAPTED_SYMMETRY_IOU:
        # Prefer the finest valid rotational fold so 12-fold/8-fold motifs don't resolve to 90 deg due to pixel rounding
        for ang, r_iou in rot_scores:
            if r_iou >= max(HERO_ADAPTED_SYMMETRY_IOU, best_rot_iou - 0.12, 0.85):
                best_rot_angle = ang
                best_rot_iou = r_iou
                break
        return "rotational", best_rot_angle, best_rot_iou, (cx, cy)
    if bil_iou >= HERO_ADAPTED_SYMMETRY_IOU:
        return "bilateral", 0.0, bil_iou, (cx, cy)
    return "none", None, max(best_rot_iou, bil_iou), (cx, cy)


def _measure_rotational_dn_mask(adapted_mask: np.ndarray) -> Tuple[Optional[float], float, Optional[Tuple[float, float]]]:
    """Measure finest local rotational Dn symmetry on an adapted sub-component (ignoring semantic keywords)."""
    m = np.asarray(adapted_mask, dtype=bool)
    ys, xs = np.where(m)
    if len(ys) < 48:
        return None, 0.0, None
    cx = float(xs.mean())
    cy = float(ys.mean())
    rot_scores: List[Tuple[float, float]] = []
    best_ang: Optional[float] = None
    best_iou = 0.0
    for ang in (30.0, 45.0, 60.0, 72.0, 90.0):
        rot_m = _rotate_around_pt(m, cx, cy, ang)
        r_iou = float((m & rot_m).sum()) / float(max(1, (m | rot_m).sum()))
        rot_scores.append((ang, r_iou))
        if r_iou > best_iou:
            best_iou = r_iou
            best_ang = ang
    if best_iou < 0.78:
        return None, best_iou, (cx, cy)
    for ang, r_iou in rot_scores:
        if r_iou >= max(0.78, best_iou - 0.12, 0.84):
            return ang, r_iou, (cx, cy)
    return best_ang, best_iou, (cx, cy)


def _evaluate_unoccluded_layer_symmetry(
    layer_mask: np.ndarray,
    adapted_mask: np.ndarray,
    sym_type: str,
    rot_angle: Optional[float],
    cx: float,
    cy: float,
    occ_mask: np.ndarray,
    ppm: float,
) -> Optional[float]:
    """Evaluate unoccluded per-layer SVG symmetry around local centroid/polar axis (returns effective symmetry IoU or None if occluded)."""
    if sym_type not in ("bilateral", "rotational"):
        return None
    ad_area = int(adapted_mask.sum())
    if ad_area < 32:
        return None
    k_roi_sz = max(5, int(round(4.0 * ppm)) | 1)
    kern_roi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_roi_sz, k_roi_sz))
    hero_roi = cv2.dilate(adapted_mask.astype(np.uint8), kern_roi) > 0
    layer_local = np.asarray(layer_mask, dtype=bool) & hero_roi
    if int(layer_local.sum()) < max(24, int(round(0.20 * float(ad_area)))):
        return None

    occ = np.asarray(occ_mask, dtype=bool)
    layer_vis = layer_local & (~occ)
    if sym_type == "rotational" and rot_angle is not None and rot_angle > 0.0:
        ang = float(rot_angle)
        centers_try: List[Tuple[float, float]] = [(float(cx), float(cy))]
        if float((layer_local & occ).sum()) <= 0.35 * float(max(1, int(layer_local.sum()))):
            ys_lc, xs_lc = np.where(layer_vis)
            if len(ys_lc) >= 24:
                cx_l = float(xs_lc.mean())
                cy_l = float(ys_lc.mean())
                if math.hypot(cx_l - float(cx), cy_l - float(cy)) <= 0.45 * float(ppm):
                    centers_try.append((cx_l, cy_l))

        n_sec = max(3, int(round(360.0 / ang)))
        wedge_deg = 360.0 / float(n_sec)
        ys_a, xs_a = np.where(adapted_mask)
        ys_l, xs_l = np.where(layer_vis)
        best_rot_iou: Optional[float] = None

        for cx_t, cy_t in centers_try:
            valid_rot = (~occ) & _rotate_around_pt(~occ, cx_t, cy_t, ang) & hero_roi
            if int((valid_rot & adapted_mask).sum()) < max(24, int(round(0.35 * float(ad_area)))):
                continue
            rot_l = _rotate_around_pt(layer_vis, cx_t, cy_t, ang)
            a = layer_vis & valid_rot
            b = rot_l & valid_rot
            if int((a | b).sum()) < 24:
                continue
            eff_iou = float((a & b).sum()) / float(max(1, (a | b).sum()))

            # Polar-axis wedge check across mid + outer annuli; evaluate at the tip-centered phase
            # (max over 0 and 0.5*wedge_deg so wedge boundaries do not bisect cardinal/45-deg star tips)
            dy_a = ys_a.astype(np.float32) - float(cy_t)
            dx_a = xs_a.astype(np.float32) - float(cx_t)
            r_a = np.sqrt(dx_a * dx_a + dy_a * dy_a)
            r_max_a = float(np.percentile(r_a, 98)) if len(r_a) > 0 else 0.0
            dy_l = ys_l.astype(np.float32) - float(cy_t)
            dx_l = xs_l.astype(np.float32) - float(cx_t)
            r_l = np.sqrt(dx_l * dx_l + dy_l * dy_l)
            r_max_l = float(np.percentile(r_l, 98)) if len(r_l) > 0 else r_max_a
            r_in_check = 0.86 * r_max_a
            is_solid_disc_ad = False
            if r_in_check >= 4.0:
                iy0 = max(0, int(math.floor(cy_t - r_in_check)))
                iy1 = min(layer_local.shape[0], int(math.ceil(cy_t + r_in_check)) + 1)
                ix0 = max(0, int(math.floor(cx_t - r_in_check)))
                ix1 = min(layer_local.shape[1], int(math.ceil(cx_t + r_in_check)) + 1)
                yy_s, xx_s = np.ogrid[iy0:iy1, ix0:ix1]
                in_disk_s = (
                    ((yy_s.astype(np.float32) - float(cy_t)) ** 2 + (xx_s.astype(np.float32) - float(cx_t)) ** 2)
                    <= (r_in_check * r_in_check)
                ) & (~occ[iy0:iy1, ix0:ix1])
                in_disk_n = int(in_disk_s.sum())
                if in_disk_n >= 24:
                    ad_disk_fill = float((adapted_mask[iy0:iy1, ix0:ix1] & in_disk_s).sum()) / float(in_disk_n)
                    is_solid_disc_ad = ad_disk_fill >= 0.94
            for r_frac in (() if is_solid_disc_ad else (0.55, 0.76, 0.86)):
                r_core_a = r_frac * r_max_a
                r_core_l = r_frac * r_max_l
                outer_ad = r_a >= r_core_a
                outer_l = r_l >= r_core_l
                if int(outer_ad.sum()) < 24 or int(outer_l.sum()) < 12:
                    continue
                ang_a_base = (np.degrees(np.arctan2(dy_a[outer_ad], dx_a[outer_ad])) + 360.0) % 360.0
                ang_l_base = (np.degrees(np.arctan2(dy_l[outer_l], dx_l[outer_l])) + 360.0) % 360.0
                occ_outer = occ[ys_a[outer_ad], xs_a[outer_ad]]
                phase_ratios: List[float] = []
                for phase_deg in (0.0, 0.5 * wedge_deg):
                    sec_a = np.floor((ang_a_base + phase_deg) / wedge_deg).astype(np.int32) % n_sec
                    ad_counts = [int((sec_a == s).sum()) for s in range(n_sec)]
                    unocc_secs = [
                        s for s in range(n_sec)
                        if ad_counts[s] > 0 and (float((occ_outer & (sec_a == s)).sum()) / float(ad_counts[s])) < 0.15
                    ]
                    if len(unocc_secs) < 3:
                        continue
                    ad_med = float(np.median([ad_counts[s] for s in unocc_secs]))
                    ad_min_ratio = float(min(ad_counts[s] for s in unocc_secs)) / max(1.0, ad_med)
                    if ad_min_ratio < 0.70:
                        continue
                    sec_l = np.floor((ang_l_base + phase_deg) / wedge_deg).astype(np.int32) % n_sec
                    svg_counts = {s: int((sec_l == s).sum()) for s in unocc_secs}
                    svg_med = float(np.median(list(svg_counts.values())))
                    if svg_med >= 4.0:
                        phase_ratios.append(float(min(svg_counts.values())) / svg_med)
                if phase_ratios:
                    min_phase_ratio = min(phase_ratios)
                    if min_phase_ratio < 0.55:
                        eff_iou = min(eff_iou, min_phase_ratio)
            if best_rot_iou is None or eff_iou > best_rot_iou:
                best_rot_iou = eff_iou
        return best_rot_iou

    valid_bil = (~occ) & _flip_lr_around_cx(~occ, cx) & hero_roi
    if int((valid_bil & adapted_mask).sum()) < max(24, int(round(0.35 * float(ad_area)))):
        return None
    flip_l = _flip_lr_around_cx(layer_vis, cx)
    a = layer_vis & valid_bil
    b = flip_l & valid_bil
    if int((a | b).sum()) < 24:
        return None
    return float((a & b).sum()) / float(max(1, (a | b).sum()))


def audit_hero_object_guarantee(
    svg_text: str,
    w_mm: float,
    h_mm: float,
    adapted_rgb: Optional[np.ndarray],
    adaptation_plan: Optional[Dict[str, Any]],
    focal_heroes: Optional[List[Dict[str, Any]]] = None,
    mode: str = "shadowbox_framed",
    raw_masks: Optional[List[np.ndarray]] = None,
    planned_hexes: Optional[List[str]] = None,
    *,
    budget_compressed: bool = False,
    layer_metadata: Optional[Sequence[Any]] = None,
    object_assemblies: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Audit compiled SVG layers for hero visibility, rim contrast, color survival, shape fidelity, and swatch survival."""
    del raw_masks  # Kept for signature compatibility; audit evaluates compiled SVG truth directly.
    ppm = 8.0
    parsed_layers = parse_svg_cut_layers_to_polygons(svg_text)
    if not parsed_layers:
        return {"applicable": False, "passed": True, "heroes": [], "severe_defects": []}

    svg_masks, svg_hexes, _svg_ids = _rasterize_parsed_layers(parsed_layers, w_mm, h_mm, ppm=ppm)
    h, w = svg_masks[0].shape[:2]

    vis_z = np.full((h, w), -1, dtype=np.int32)
    vis_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    for z, (m, hx) in enumerate(zip(svg_masks, svg_hexes)):
        fg = m > 0
        vis_z[fg] = z
        vis_rgb[fg] = _hex_to_rgb_tuple(hx)
    vis_lab = _rgb_array_to_cielab(vis_rgb)

    frame_idxs = _find_top_frame_indices(parsed_layers, w_mm, h_mm, mode=mode)
    frame_set = set(frame_idxs)
    banner_set = _find_banner_layer_indices(parsed_layers, frame_set, w_mm, h_mm)

    frame_bezel_mask = np.zeros((h, w), dtype=bool)
    for z in frame_idxs:
        frame_bezel_mask |= (svg_masks[z] > 0)
    banner_mask = np.zeros((h, w), dtype=bool)
    for z in banner_set:
        banner_mask |= (svg_masks[z] > 0)

    is_lightbox = str(mode or "").strip().lower() == "led_lightbox"
    plan_z_planes = _extract_plan_z_planes(adaptation_plan)
    merged_heroes = _merge_hero_declarations(focal_heroes, adaptation_plan)

    aligned_adapted_lab: Optional[np.ndarray] = None
    affine_norm = (0.0, 1.0, 0.0, 1.0)
    global_bg_lab = np.array([50.0, 0.0, 0.0], dtype=np.float32)
    if adapted_rgb is not None and np.asarray(adapted_rgb).ndim == 3:
        ad_arr = np.ascontiguousarray(adapted_rgb, dtype=np.uint8)
        aligned_rgb, affine_norm = _align_adapted_to_svg(
            ad_arr, svg_masks, banner_set, frame_set, mode, w_mm=w_mm, h_mm=h_mm, ppm=ppm, svg_hexes=svg_hexes
        )
        aligned_adapted_lab = _rgb_array_to_cielab(aligned_rgb)
        global_bg_lab = _estimate_global_backdrop_lab(aligned_adapted_lab, (~frame_bezel_mask) & (~banner_mask))

    defects: List[SevereDefect] = []

    # Check E: Planned swatch survival (non-lightbox; skipped when user explicitly budget-compressed interior layers)
    if (not is_lightbox) and (not budget_compressed):
        defects.extend(
            _audit_planned_swatch_survival(
                plan_z_planes,
                planned_hexes,
                aligned_adapted_lab,
                svg_hexes,
                frame_set,
                banner_set,
                frame_bezel_mask,
                banner_mask,
            )
        )

    if not merged_heroes or (aligned_adapted_lab is None and not any(hr.get("mask") is not None for hr in merged_heroes)):
        return {
            "applicable": bool(defects),
            "passed": len(defects) == 0,
            "heroes": [],
            "severe_defects": [d.to_dict() for d in defects],
        }

    # Build palette lookup for target swatch scoring & multi-color hero collapse checks
    plan_z_lab_map: Dict[int, np.ndarray] = {}
    plan_palette_labs: List[np.ndarray] = []
    for p in plan_z_planes:
        try:
            hx = normalize_hex_color(str(p.get("swatch_hex") or ""))
            lab_v = _hex_to_cielab(hx)
            plan_palette_labs.append(lab_v)
            if p.get("z_idx") is not None:
                plan_z_lab_map[int(p["z_idx"])] = lab_v
        except ValueError:
            pass

    # Consensus bbox_1000 orientation vote ([xmin,ymin,xmax,ymax] vs [ymin,xmin,ymax,xmax])
    xy_votes = 0.0
    yx_votes = 0.0
    per_hero_orient_scores: List[Tuple[float, float]] = []
    for hr in merged_heroes:
        bb = hr.get("bbox_1000")
        if aligned_adapted_lab is not None and isinstance(bb, (list, tuple)) and len(bb) == 4:
            tz = hr.get("target_z_idx")
            t_lab = plan_z_lab_map.get(int(tz)) if tz is not None else None
            s_xy, s_yx = _score_bbox_orientation(
                bb, str(hr.get("name") or ""), t_lab, aligned_adapted_lab, global_bg_lab, affine_norm
            )
            per_hero_orient_scores.append((s_xy, s_yx))
            xy_votes += s_xy
            yx_votes += s_yx
        else:
            per_hero_orient_scores.append((0.0, 0.0))
    consensus_xy = xy_votes >= yx_votes

    k_collar = max(5, int(round(7.0 * ppm)) | 1)
    kern_collar = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_collar, k_collar))
    k_dil25 = max(5, int(round(5.0 * ppm)) | 1)
    kern_dil25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_dil25, k_dil25))
    n_interior_layers = max(1, len(svg_masks) - len(frame_set) - len(banner_set))

    # Pre-build intended masks for every hero so collar contrast can exclude neighboring heroes
    hero_entries: List[Tuple[Dict[str, Any], np.ndarray, bool, bool, Optional[int], str]] = []
    all_heroes_union = np.zeros((h, w), dtype=bool)
    organic_exempt_union = np.zeros((h, w), dtype=bool)
    for hr, (s_xy, s_yx) in zip(merged_heroes, per_hero_orient_scores):
        name = str(hr.get("name") or "focal_hero")
        hero_role = str(hr.get("role") or "")
        is_open_frame = bool(_OPEN_FRAME_HERO_RE.search(name) or _OPEN_FRAME_HERO_RE.search(hero_role))
        is_plural = bool(_PLURAL_HERO_RE.search(name)) or bool(hr.get("allow_multipiece"))
        # Honor consensus orientation unless an individual hero overwhelmingly contradicts it
        use_xy = consensus_xy if abs(s_xy - s_yx) < 3.0 else (s_xy >= s_yx)
        bbox_px = _resolve_hero_bbox_px(hr, use_xy, w, h, affine_norm)
        tz = hr.get("target_z_idx")
        t_lab = plan_z_lab_map.get(int(tz)) if tz is not None else None
        if aligned_adapted_lab is not None:
            m_int = _build_intended_hero_mask(
                hr, bbox_px, aligned_adapted_lab, global_bg_lab, t_lab, frame_bezel_mask, ppm, is_plural, affine_norm=affine_norm
            )
        else:
            m_int = _build_intended_hero_mask(
                hr, None, np.zeros((h, w, 3), dtype=np.float32), global_bg_lab, t_lab, frame_bezel_mask, ppm, is_plural, affine_norm=affine_norm
            )
        m_int = m_int & (~frame_bezel_mask) & (~banner_mask)
        open_fg_thresh: Optional[int] = None
        if is_open_frame and aligned_adapted_lab is not None and int(m_int.sum()) >= 24:
            m_int, open_fg_thresh = _refine_open_frame_intended_mask(
                m_int,
                aligned_adapted_lab,
                tz,
                plan_z_lab_map,
                svg_hexes,
                frame_set,
                banner_set,
                vis_z,
                frame_bezel_mask,
                banner_mask,
                global_bg_lab,
                kern_collar,
                n_interior_layers,
            )
        if int(m_int.sum()) >= 24:
            lbl_txt = re.sub(r"[_\-]+", " ", f"{name} {hero_role}")
            if _ASYMMETRIC_ORGANIC_HERO_RE.search(lbl_txt) and not _SYMMETRIC_GEOM_HERO_RE.search(lbl_txt):
                organic_exempt_union |= m_int
            hero_entries.append((hr, m_int, is_plural, is_open_frame, open_fg_thresh, hero_role))
            all_heroes_union |= m_int

    int_svg_indices = [z for z in range(len(svg_masks)) if z not in frame_set and z not in banner_set]
    top_interior_svg_z = max(int_svg_indices, default=max(0, len(svg_masks) - 1))
    top_interior_z = max(
        int_svg_indices + list(plan_z_lab_map.keys()),
        default=max(0, len(svg_masks) - 1),
    )

    plan_dict_h = adaptation_plan if isinstance(adaptation_plan, dict) else {}
    raw_plan_h = plan_dict_h.get("raw_plan") if isinstance(plan_dict_h.get("raw_plan"), dict) else {}
    eff_style_h = str(plan_dict_h.get("style_profile") or raw_plan_h.get("style_profile") or "classic").strip().lower()
    eff_cum_h = bool(
        plan_dict_h.get("diecut_cumulative_aperture_stack")
        or raw_plan_h.get("diecut_cumulative_aperture_stack", False)
    )
    obj_native_active = is_object_native_mode_enabled(
        style_profile=eff_style_h,
        diecut_cumulative_aperture_stack=eff_cum_h,
        mode=mode,
    )
    eff_layer_meta_h: Sequence[Any] = (
        layer_metadata
        if layer_metadata is not None
        else (plan_dict_h.get("layer_metadata") or plan_dict_h.get("layer_meta") or ())
    )
    assemblies_already_remapped = object_assemblies is not None
    eff_assemblies_h: Sequence[Any] = (
        object_assemblies
        if assemblies_already_remapped
        else (plan_dict_h.get("object_assemblies") or raw_plan_h.get("object_assemblies") or ())
    )
    amodal_parent_svg_zs: set[int] = set()
    amodal_completed_svg_zs: set[int] = set()
    asm_children_by_svg_z: Dict[int, set[int]] = {}
    asm_group_by_svg_z: Dict[int, set[int]] = {}
    if obj_native_active:
        def _meta_get(m: Any, k: str) -> Any:
            return m.get(k) if isinstance(m, dict) else getattr(m, k, None)

        plan_z_to_svg_z: Dict[int, int] = {}
        for pz_k, plab_v in plan_z_lab_map.items():
            matches_z = [
                z_s for z_s in int_svg_indices
                if float(np.linalg.norm(_hex_to_cielab(svg_hexes[z_s]) - plab_v)) <= 16.0
            ]
            if matches_z:
                plan_z_to_svg_z[int(pz_k)] = max(matches_z)
            elif 0 <= int(pz_k) < len(svg_masks) and int(pz_k) not in frame_set and int(pz_k) not in banner_set:
                plan_z_to_svg_z[int(pz_k)] = int(pz_k)

        for lidx, lm in enumerate(eff_layer_meta_h or ()):
            if lidx not in int_svg_indices:
                continue
            ac = bool(_meta_get(lm, "amodal_completed"))
            sm = str(_meta_get(lm, "support_mode") or "").strip().lower()
            if ac or sm in ("amodal_base", "occluded_subpart"):
                amodal_parent_svg_zs.add(int(lidx))
                amodal_completed_svg_zs.add(int(lidx))
            sup_li = _meta_get(lm, "support_layer_idx")
            if sup_li is not None and not isinstance(sup_li, bool):
                try:
                    si = int(sup_li)
                    if 0 <= si < lidx and si in int_svg_indices:
                        asm_children_by_svg_z.setdefault(si, set()).add(int(lidx))
                        amodal_parent_svg_zs.add(si)
                except (TypeError, ValueError):
                    pass
        by_aid_h: Dict[str, List[int]] = {}
        for lidx, lm in enumerate(eff_layer_meta_h or ()):
            if lidx not in int_svg_indices:
                continue
            aids = _meta_get(lm, "assembly_ids")
            if isinstance(aids, (list, tuple)):
                for aid in aids:
                    if str(aid or "").strip():
                        by_aid_h.setdefault(str(aid).strip(), []).append(int(lidx))
        for zs_aid in by_aid_h.values():
            for zi_a in zs_aid:
                asm_group_by_svg_z.setdefault(zi_a, set()).update(zs_aid)
        int_svg_set = set(int_svg_indices)

        def _map_asm_z_to_svg(z_val: int) -> Optional[int]:
            zi = int(z_val)
            if assemblies_already_remapped:
                return zi if zi in int_svg_set else None
            return plan_z_to_svg_z.get(zi, zi if zi in int_svg_set else None)

        for asm in eff_assemblies_h or ():
            if not isinstance(asm, dict):
                continue
            parts_a = [
                pt
                for pt in (asm.get("parts") or ())
                if isinstance(pt, dict) and pt.get("z_idx") is not None and not isinstance(pt.get("z_idx"), bool)
            ]
            svg_zs_a: List[int] = []
            children_map_p: Dict[int, List[int]] = {}
            for pt in parts_a:
                pz = int(pt["z_idx"])
                sz = _map_asm_z_to_svg(pz)
                if sz is not None:
                    svg_zs_a.append(sz)
                pzi = pt.get("parent_z_idx")
                if pzi is not None and not isinstance(pzi, bool):
                    children_map_p.setdefault(int(pzi), []).append(pz)
            for sz_a in svg_zs_a:
                asm_group_by_svg_z.setdefault(sz_a, set()).update(svg_zs_a)
            for pt in parts_a:
                pz = int(pt["z_idx"])
                sm_p = str(pt.get("support_mode") or "").strip().lower()
                sz_p = _map_asm_z_to_svg(pz)
                if sz_p is None:
                    continue
                if sm_p in ("amodal_base", "occluded_subpart") or pz in children_map_p:
                    amodal_parent_svg_zs.add(sz_p)
                if sm_p in ("amodal_base", "occluded_subpart"):
                    amodal_completed_svg_zs.add(sz_p)
                # Transitive descendants in SVG index space
                stack_d = list(children_map_p.get(pz, ()))
                seen_d: set[int] = {pz}
                while stack_d:
                    cur_d = stack_d.pop()
                    if cur_d in seen_d:
                        continue
                    seen_d.add(cur_d)
                    sz_d = _map_asm_z_to_svg(cur_d)
                    if sz_d is not None and sz_d > sz_p:
                        asm_children_by_svg_z.setdefault(sz_p, set()).add(sz_d)
                    stack_d.extend(children_map_p.get(cur_d, ()))
    svg_z_labs: List[np.ndarray] = [_hex_to_cielab(hx_s) for hx_s in svg_hexes]
    ref_z_labs: Dict[int, np.ndarray] = dict(plan_z_lab_map)
    for z_s, hx_s in enumerate(svg_hexes):
        if z_s not in ref_z_labs and z_s not in frame_set and z_s not in banner_set:
            ref_z_labs[int(z_s)] = svg_z_labs[z_s]
    ad_nz_full: Optional[np.ndarray] = None
    ad_de_full: Optional[np.ndarray] = None
    de_svg_ad_full: Optional[np.ndarray] = (
        np.linalg.norm(vis_lab - aligned_adapted_lab, axis=-1)
        if aligned_adapted_lab is not None
        else None
    )
    if aligned_adapted_lab is not None and ref_z_labs:
        p_ids_full = sorted(ref_z_labs.keys())
        p_stack_full = np.stack([ref_z_labs[j] for j in p_ids_full], axis=0)
        dists_full = np.linalg.norm(aligned_adapted_lab[:, :, None, :] - p_stack_full[None, None, :, :], axis=3)
        min_i_full = np.argmin(dists_full, axis=2)
        ad_nz_full = np.asarray(p_ids_full, dtype=np.int32)[min_i_full]
        ad_de_full = np.take_along_axis(dists_full, min_i_full[:, :, None], axis=2)[:, :, 0]

    per_hero_reports: List[Dict[str, Any]] = []
    for idx_h, (hr, m_int, is_plural, is_open_frame, open_fg_thresh, hero_role) in enumerate(hero_entries):
        name = str(hr.get("name") or "focal_hero")
        intended_px_raw = int(m_int.sum())
        if float(intended_px_raw) / (ppm * ppm) < 10.0:
            continue

        raw_tz = hr.get("target_z_idx")
        eff_svg_tz: Optional[int] = int(raw_tz) if raw_tz is not None else None
        t_lab_hero: Optional[np.ndarray] = None
        hero_swatch_merged = False
        if raw_tz is not None:
            tz_int_raw = int(raw_tz)
            t_lab_hero = plan_z_lab_map.get(tz_int_raw) if tz_int_raw in plan_z_lab_map else ref_z_labs.get(tz_int_raw)
            if t_lab_hero is not None and int_svg_indices:
                matching_svg_zs = [
                    z_s for z_s in int_svg_indices
                    if float(np.linalg.norm(svg_z_labs[z_s] - t_lab_hero)) <= 16.0
                ]
                if matching_svg_zs:
                    eff_svg_tz = max(matching_svg_zs)
                elif budget_compressed:
                    hero_swatch_merged = True
        if eff_svg_tz is not None and top_interior_svg_z >= 0 and eff_svg_tz > top_interior_svg_z:
            eff_svg_tz = top_interior_svg_z
        if hero_swatch_merged:
            continue

        intent_z0_m = np.zeros((h, w), dtype=bool)
        nested_lower_m = np.zeros((h, w), dtype=bool)
        fg_occ_m = np.zeros((h, w), dtype=bool)
        ad_higher_near: Optional[np.ndarray] = None
        if (
            (not is_open_frame)
            and aligned_adapted_lab is not None
            and ad_nz_full is not None
            and ad_de_full is not None
            and raw_tz is not None
            and eff_svg_tz is not None
        ):
            tz_int = int(raw_tz)
            # (a) Verified z=0 luminous doorway/window/stained-glass apertures present in BOTH adapted_rgb and compiled SVG
            if 0 in ref_z_labs and tz_int >= 1 and float(ref_z_labs[0][0]) >= 62.0 and (
                t_lab_hero is None or float(np.linalg.norm(ref_z_labs[0] - t_lab_hero)) >= 18.0
            ):
                cand_z0 = m_int & (ad_nz_full == 0) & (ad_de_full <= 22.0) & (vis_z == 0)
                is_stained_or_lantern = bool(
                    re.search(
                        r"\b(rose|window|windows|stained|lantern|lanterns|mandala|tracery|gazebo|arch)\b",
                        f"{name} {hero_role}",
                        re.IGNORECASE,
                    )
                )
                max_z0_frac = 0.72 if is_stained_or_lantern else 0.45
                if 0 < int(cand_z0.sum()) <= int(round(max_z0_frac * float(intended_px_raw))):
                    intent_z0_m = cand_z0
            # (b) Declared lower-z sibling hero nested inside an encompassing bbox_1000 hero
            if hr.get("mask") is None and tz_int >= 2:
                cand_low = np.zeros((h, w), dtype=bool)
                for idx_o, (hr_o, m_o, _, _, _, _) in enumerate(hero_entries):
                    if idx_o == idx_h or hr_o.get("target_z_idx") is None:
                        continue
                    otz = int(hr_o["target_z_idx"])
                    if 0 < otz < tz_int:
                        cand_low |= (m_int & m_o & (ad_nz_full == otz) & (ad_de_full <= 24.0) & (vis_z == otz))
                if 0 < int(cand_low.sum()) <= int(round(0.35 * float(intended_px_raw))):
                    nested_lower_m = cand_low
            # (c) Valid higher-z (z > eff_svg_tz) foreground occlusion on mid-ground heroes (clouds, snow, garlands, etc.)
            if eff_svg_tz < top_interior_svg_z and tz_int < top_interior_z:
                ad_hi_mask = (ad_nz_full > tz_int) & (ad_de_full <= 26.0)
                if ad_hi_mask.any():
                    ad_higher_near = cv2.dilate(ad_hi_mask.astype(np.uint8), kern_dil25) > 0
                    cand_fg_occ = m_int & (~intent_z0_m) & (~nested_lower_m) & (vis_z > eff_svg_tz) & ad_higher_near
                    rem_after_occ = int((m_int & (~intent_z0_m) & (~nested_lower_m) & (~cand_fg_occ)).sum())
                    if cand_fg_occ.any() and rem_after_occ >= max(24, int(round(0.30 * float(intended_px_raw)))):
                        fg_occ_m = cand_fg_occ
                if (
                    obj_native_active
                    and eff_svg_tz in amodal_parent_svg_zs
                    and 0 <= eff_svg_tz < len(svg_masks)
                ):
                    asm_child_zs = asm_children_by_svg_z.get(eff_svg_tz, set())
                    if asm_child_zs:
                        phys_back = svg_masks[eff_svg_tz] > 0
                        asm_occ = (
                            m_int
                            & (~intent_z0_m)
                            & (~nested_lower_m)
                            & np.isin(vis_z, sorted(asm_child_zs))
                            & phys_back
                        )
                        if asm_occ.any():
                            fg_occ_m = fg_occ_m | asm_occ

        is_amodal_parent_hero = bool(
            obj_native_active
            and eff_svg_tz is not None
            and eff_svg_tz in amodal_parent_svg_zs
            and 0 <= eff_svg_tz < len(svg_masks)
        )
        if is_amodal_parent_hero and (not fg_occ_m.any()) and eff_svg_tz is not None:
            asm_child_zs_fb = asm_children_by_svg_z.get(eff_svg_tz, set())
            if asm_child_zs_fb:
                phys_back_fb = svg_masks[eff_svg_tz] > 0
                asm_occ_fb = (
                    m_int
                    & (~intent_z0_m)
                    & (~nested_lower_m)
                    & np.isin(vis_z, sorted(asm_child_zs_fb))
                    & phys_back_fb
                )
                if asm_occ_fb.any():
                    fg_occ_m = asm_occ_fb

        m_eval = m_int & (~intent_z0_m) & (~nested_lower_m)
        intended_px = int(m_eval.sum())
        intended_area_mm2 = float(intended_px) / (ppm * ppm)
        if intended_area_mm2 < 10.0 or intended_px < 24:
            continue

        # Exterior 3.5 mm local collar excluding other heroes, bezel, and banner.
        # Step clear of any 2.5 mm peel-hardening overhang around m_eval (and exclude layers >= eff_svg_tz
        # or hero-confined constituent layers) so dilated multi-layer hero bodies never drag local_bg_z up.
        dil_collar = cv2.dilate(m_eval.astype(np.uint8), kern_collar) > 0
        dil_overhang = cv2.dilate(m_eval.astype(np.uint8), kern_dil25) > 0
        other_heroes = all_heroes_union & (~m_int)
        c_bg = dil_collar & (~m_eval) & (~other_heroes) & (~frame_bezel_mask) & (~banner_mask) & (vis_z >= 0)
        if int(c_bg.sum()) < 16:
            c_bg = dil_collar & (~m_eval) & (~frame_bezel_mask) & (~banner_mask) & (vis_z >= 0)

        # For multi-layer heroes (or bbox_1000 heroes where peel-hardening overhangs pollute c_bg), step clear
        # of any 2.5 mm overhang around m_eval and exclude hero-confined lower constituent layers.
        # Keep adjacent < eff_svg_tz backing layers for focused single-layer peeler masks (e.g. white cab on dark chassis).
        has_lower_hero_layers = bool(
            eff_svg_tz is not None
            and eff_svg_tz >= 2
            and int((m_eval & (vis_z >= 1) & (vis_z < eff_svg_tz)).sum()) >= max(24, int(round(0.20 * float(intended_px))))
        )
        c_bg_outer = c_bg & (~dil_overhang) if (hr.get("mask") is None or has_lower_hero_layers) else c_bg
        if eff_svg_tz is not None and eff_svg_tz >= 1:
            c_bg_outer_lt = c_bg_outer & (vis_z < eff_svg_tz)
            if int(c_bg_outer_lt.sum()) >= 16:
                c_bg_outer = c_bg_outer_lt
        if int(c_bg_outer.sum()) >= 16 and not is_open_frame and (hr.get("mask") is None or has_lower_hero_layers):
            # Exclude constituent lower layers confined primarily inside m_eval (e.g. L04 lower van body)
            hero_confined_zs: List[int] = []
            for z_cand in np.unique(vis_z[c_bg_outer]).tolist():
                if z_cand < 0:
                    continue
                in_hero_z = int((m_eval & (vis_z == z_cand)).sum())
                if in_hero_z >= max(24, int(round(0.18 * float(intended_px)))):
                    ext_z = int(((svg_masks[z_cand] > 0) & (~dil_collar) & (~frame_bezel_mask) & (~banner_mask)).sum())
                    if ext_z < in_hero_z:
                        hero_confined_zs.append(int(z_cand))
            if hero_confined_zs:
                c_bg_clean = c_bg_outer & (~np.isin(vis_z, hero_confined_zs))
                if int(c_bg_clean.sum()) >= 16:
                    c_bg_outer = c_bg_clean

        c_bg_z_src = c_bg_outer if int(c_bg_outer.sum()) >= 16 else (
            (c_bg & (vis_z < eff_svg_tz))
            if (eff_svg_tz is not None and eff_svg_tz >= 1 and int((c_bg & (vis_z < eff_svg_tz)).sum()) >= 16)
            else c_bg
        )
        # For focused single-layer peeler masks (e.g. L05 white van cab resting atop L04 dark chassis),
        # sibling heroes in other_heroes may mask out the underlying layer right around the seam;
        # fall back to the unmasked collar < eff_svg_tz if excluding other_heroes dropped local_bg_z too low.
        if (
            hr.get("mask") is not None
            and (not has_lower_hero_layers)
            and eff_svg_tz is not None
            and eff_svg_tz >= 2
        ):
            c_bg_raw_lt = dil_collar & (~m_eval) & (~frame_bezel_mask) & (~banner_mask) & (vis_z >= 0) & (vis_z < eff_svg_tz)
            if int(c_bg_raw_lt.sum()) >= 16:
                raw_med_z = int(np.median(vis_z[c_bg_raw_lt]))
                if int(c_bg_z_src.sum()) < 16 or raw_med_z > int(np.median(vis_z[c_bg_z_src])):
                    c_bg_z_src = c_bg_raw_lt
        if int(c_bg_z_src.sum()) >= 16:
            local_bg_z = int(np.median(vis_z[c_bg_z_src]))
        else:
            local_bg_z = 0 if mode in ("diecut_cake_topper", "diecut_ornament") else 1
        if eff_svg_tz is not None and eff_svg_tz >= 1:
            local_bg_z = min(local_bg_z, max(0, min(eff_svg_tz, len(svg_masks) - 1) - 1))

        bg_lab_mask = c_bg_z_src & (vis_z <= local_bg_z)
        if int(bg_lab_mask.sum()) < 16:
            bg_lab_mask = c_bg_z_src if int(c_bg_z_src.sum()) >= 16 else c_bg
        local_bg_lab = (
            np.median(vis_lab[bg_lab_mask], axis=0).astype(np.float32)
            if int(bg_lab_mask.sum()) >= 1
            else global_bg_lab
        )

        # Exclude verified local_bg_z (and lower backdrop) corners/clouds swept into coarse bbox_1000 heroes
        # when present in BOTH adapted_rgb & compiled SVG, and prune tiny disconnected stray fragments left outside.
        if (
            (not is_open_frame)
            and hr.get("mask") is None
            and ad_nz_full is not None
            and ad_de_full is not None
            and raw_tz is not None
            and 1 <= local_bg_z < int(raw_tz)
        ):
            bg_bleed = m_eval & (~fg_occ_m) & (ad_nz_full <= local_bg_z) & (ad_de_full <= 22.0) & (vis_z <= local_bg_z)
            if 0 < int(bg_bleed.sum()) <= int(round(0.40 * float(intended_px))):
                rem_after_bleed = m_eval & (~bg_bleed)
                if int(rem_after_bleed.sum()) >= max(24, int(round(0.45 * float(intended_px)))):
                    m_eval = rem_after_bleed
                    if not is_plural:
                        nc_b, lbl_b, st_b, _ = cv2.connectedComponentsWithStats(m_eval.astype(np.uint8))
                        if nc_b > 2:
                            mx_b = max(int(st_b[ci, cv2.CC_STAT_AREA]) for ci in range(1, nc_b))
                            keep_b = np.zeros_like(m_eval)
                            for ci in range(1, nc_b):
                                if int(st_b[ci, cv2.CC_STAT_AREA]) >= max(24, int(round(0.08 * float(mx_b)))):
                                    keep_b |= (lbl_b == ci)
                            if int(keep_b.sum()) >= 24:
                                m_eval = keep_b
                    intended_px = int(m_eval.sum())
                    intended_area_mm2 = float(intended_px) / (ppm * ppm)
                    if intended_area_mm2 < 10.0 or intended_px < 24:
                        continue

        eff_vis_floor_z = (
            max(local_bg_z, min(len(svg_masks) - 1, int(open_fg_thresh)) - 1)
            if (is_open_frame and open_fg_thresh is not None and open_fg_thresh >= 2)
            else local_bg_z
        )

        # Foreground hero mask rendered above local background and unoccluded by frame bezel / banner.
        # For non-open-frame heroes, any cardstock layer above local_bg_z that contrasts (dE >= 18) with the
        # local backdrop collar belongs to that multi-layer hero's solid cardstock stack (never a recessed hole).
        unocc_eval = m_eval & (~fg_occ_m)
        unocc_px = max(1, int(unocc_eval.sum()))
        de_vs_local_bg = np.linalg.norm(vis_lab - local_bg_lab[None, None, :], axis=-1)
        if not is_open_frame:
            multi_layer_fg_m = (
                unocc_eval
                & (~frame_bezel_mask)
                & (~banner_mask)
                & (vis_z > local_bg_z)
                & (((vis_z == eff_svg_tz) if eff_svg_tz is not None else False) | (de_vs_local_bg >= 18.0))
            )
            m_vis = (m_eval & (vis_z > eff_vis_floor_z) & (~frame_bezel_mask) & (~banner_mask)) | multi_layer_fg_m
        else:
            multi_layer_fg_m = np.zeros((h, w), dtype=bool)
            m_vis = m_eval & (vis_z > eff_vis_floor_z) & (~frame_bezel_mask) & (~banner_mask)

        # Higher-z constituent cardstock on the SAME multi-color hero (e.g. L03 Crimson star / lattice over L02 Ivory)
        # that faithfully matches adapted_rgb (dE <= 24.0) is intentional hero layering, NOT unintended fg burial.
        faithful_higher_m = np.zeros((h, w), dtype=bool)
        if (
            (not is_open_frame)
            and de_svg_ad_full is not None
            and eff_svg_tz is not None
        ):
            faithful_higher_m = (
                unocc_eval
                & (~frame_bezel_mask)
                & (~banner_mask)
                & (vis_z > eff_svg_tz)
                & (de_svg_ad_full <= 24.0)
            )
            if faithful_higher_m.any():
                m_vis = m_vis | faithful_higher_m

        # Cutout windows / doorways / stripes revealing lower cardstock layers (L00..L_{tz-1}) that faithfully
        # match adapted_rgb (dE <= 24.0) are intentional multi-sheet cutouts, NOT sunken recessed holes.
        # Include verified z=0 luminous pixels (`intent_z0_m`) when checking z_faith so gold/ivory cutout bands
        # aren't stripped before multi-layer cutout verification or connected-component bridging.
        faithful_cutout_m = np.zeros((h, w), dtype=bool)
        unocc_z0_clean = intent_z0_m & (~fg_occ_m) & (~frame_bezel_mask) & (~banner_mask)
        if (
            (not is_open_frame)
            and de_svg_ad_full is not None
            and eff_svg_tz is not None
            and eff_svg_tz >= 1
        ):
            unocc_full_z0 = unocc_eval | unocc_z0_clean
            cand_faithful = (
                unocc_full_z0
                & (vis_z >= 0)
                & (vis_z < eff_svg_tz)
                & (~frame_bezel_mask)
                & (~banner_mask)
                & (de_svg_ad_full <= 24.0)
            )
            if cand_faithful.any() and int((unocc_eval & (vis_z > eff_vis_floor_z)).sum()) >= max(
                24, int(round(0.18 * float(unocc_px)))
            ):
                # Include peel-widened edges (<= 2.5 mm of adapted pixels on that verified cutout layer) when the
                # cutout layer genuinely matches adapted_rgb (>= 50% at dE <= 24.0) and contrasts >= 24 dE with local_bg_lab.
                faithful_cutout_m = cand_faithful
                k_cw_sz = max(5, int(round(5.0 * ppm)) | 1)
                kern_cw = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cw_sz, k_cw_sz))
                for z_cut in np.unique(vis_z[cand_faithful]).tolist():
                    if z_cut < 0:
                        continue
                    z_unocc = unocc_full_z0 & (vis_z == z_cut) & (~frame_bezel_mask) & (~banner_mask)
                    z_faith = cand_faithful & (vis_z == z_cut)
                    if int(z_faith.sum()) >= max(24, int(round(0.50 * float(int(z_unocc.sum()))))):
                        z_bg_de = float(np.linalg.norm(svg_z_labs[z_cut] - local_bg_lab))
                        if z_bg_de >= 24.0:
                            dil_f = cv2.dilate(z_faith.astype(np.uint8), kern_cw) > 0
                            faithful_cutout_m |= (z_unocc & dil_f)
            # Keep faithful_cutout_m scoped to unocc_eval so verified z=0 luminous doorways (intent_z0_m)
            # excluded from m_eval are never re-added into m_fin for Check D shape fidelity,
            # while still bridging m_vis_for_cc for connected-component integrity.
            faithful_cutout_m = faithful_cutout_m & unocc_eval

        m_vis_for_cc = m_vis | faithful_cutout_m | faithful_higher_m | unocc_z0_clean
        if faithful_cutout_m.any() and m_vis_for_cc.any():
            k_cc_sz = max(5, int(round(1.0 * ppm)) | 1)
            k_cc_aa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cc_sz, k_cc_sz))
            m_vis_for_cc = m_vis_for_cc | ((cv2.morphologyEx(m_vis_for_cc.astype(np.uint8), cv2.MORPH_CLOSE, k_cc_aa) > 0) & m_eval)
        vis_px = int(m_vis.sum())
        vis_area_mm2 = float(vis_px) / (ppm * ppm)

        vis_cov = float((m_vis | (m_eval & fg_occ_m) | faithful_cutout_m).sum()) / float(intended_px)
        recessed_px = int(
            (
                unocc_eval
                & (~m_vis)
                & (~faithful_cutout_m)
                & (vis_z <= eff_vis_floor_z)
                & (~frame_bezel_mask)
                & (~banner_mask)
            ).sum()
        )
        recessed_hole_frac = float(recessed_px) / float(unocc_px)
        unintended_burial_frac = 0.0
        if (
            (not is_open_frame)
            and aligned_adapted_lab is not None
            and eff_svg_tz is not None
            and eff_svg_tz < top_interior_svg_z
        ):
            buried_cand = unocc_eval & (vis_z > eff_svg_tz) & (~faithful_higher_m)
            if is_amodal_parent_hero and buried_cand.any():
                asm_child_zs_b = asm_children_by_svg_z.get(eff_svg_tz, set())
                if asm_child_zs_b:
                    phys_back_b = svg_masks[eff_svg_tz] > 0
                    buried_cand = buried_cand & (~(np.isin(vis_z, sorted(asm_child_zs_b)) & phys_back_b))
            if t_lab_hero is not None and buried_cand.any():
                # Never treat layers matching the hero's own swatch as foreign foreground burial
                same_swatch_z = {
                    z_s for z_s in int_svg_indices
                    if float(np.linalg.norm(svg_z_labs[z_s] - t_lab_hero)) <= 18.0
                }
                if same_swatch_z:
                    buried_cand = buried_cand & (~np.isin(vis_z, list(same_swatch_z)))
            unintended_burial_px = int(buried_cand.sum())
            unintended_burial_frac = float(unintended_burial_px) / float(intended_px)

        cc_mask = m_vis_for_cc if m_vis_for_cc.any() else m_vis
        n_cc, _lbl, stats, _ = cv2.connectedComponentsWithStats(cc_mask.astype(np.uint8))
        largest_cc_px = max((int(stats[i, cv2.CC_STAT_AREA]) for i in range(1, n_cc)), default=0)
        largest_cc_share = float(largest_cc_px) / float(max(1, int(cc_mask.sum())))

        hero_defects: List[SevereDefect] = []

        # Check A: SEVERE_HERO_MISSING_OR_OCCLUDED
        check_a_reasons: List[str] = []
        if vis_cov < HERO_MIN_VISIBLE_COVERAGE:
            check_a_reasons.append(f"visible_coverage={vis_cov:.2f} < {HERO_MIN_VISIBLE_COVERAGE:.2f}")
        if recessed_hole_frac > HERO_MAX_RECESSED_HOLE_FRAC:
            check_a_reasons.append(f"recessed_hole_frac={recessed_hole_frac:.2f} > {HERO_MAX_RECESSED_HOLE_FRAC:.2f}")
        if unintended_burial_frac >= 0.35:
            check_a_reasons.append(f"unintended_fg_burial={unintended_burial_frac:.2f} >= 0.35")
        if vis_area_mm2 < HERO_MIN_VISIBLE_AREA_MM2:
            check_a_reasons.append(f"visible_area={vis_area_mm2:.1f}mm² < {HERO_MIN_VISIBLE_AREA_MM2:.1f}mm²")
        if (not is_plural) and (vis_px > 0) and (largest_cc_share < HERO_MIN_LARGEST_CC_SHARE):
            check_a_reasons.append(f"largest_cc_share={largest_cc_share:.2f} < {HERO_MIN_LARGEST_CC_SHARE:.2f}")

        if check_a_reasons:
            hero_defects.append(
                SevereDefect(
                    code="SEVERE_HERO_MISSING_OR_OCCLUDED",
                    category="hero_object",
                    target=name,
                    measured=round(vis_cov, 3),
                    threshold=HERO_MIN_VISIBLE_COVERAGE,
                    message=f"Hero '{name}' missing, fractured, or recessed: " + "; ".join(check_a_reasons) + ".",
                )
            )

        # Actual compiled SVG foreground hero silhouette inside 2.5 mm dilation of M_intended
        m_fin = (cv2.dilate(m_eval.astype(np.uint8), kern_dil25) > 0) & (vis_z > eff_vis_floor_z) & (~frame_bezel_mask) & (~banner_mask)
        if not is_open_frame and eff_svg_tz is not None:
            # Outside m_eval, exclude unrelated < eff_svg_tz scenery layers (e.g. adjacent sun disc / canyon ridge)
            # that account for < 8% of m_eval itself so the 2.5 mm shift halo stays scoped to hero layers.
            ext_halo = m_fin & (~m_eval) & (vis_z < eff_svg_tz)
            if ext_halo.any():
                non_hero_scenery_zs = [
                    int(zv) for zv in np.unique(vis_z[ext_halo]).tolist()
                    if zv >= 0 and int((m_eval & (vis_z == zv)).sum()) < max(24, int(round(0.08 * float(intended_px))))
                ]
                if non_hero_scenery_zs:
                    m_fin = m_fin & (~(ext_halo & np.isin(vis_z, non_hero_scenery_zs)))
        if multi_layer_fg_m.any() or faithful_higher_m.any():
            m_fin = m_fin | multi_layer_fg_m | faithful_higher_m
        if faithful_cutout_m.any():
            m_fin = m_fin | faithful_cutout_m
            # Close sub-0.5mm anti-aliasing border slits between hero shell and faithful cutout layers inside m_eval
            k_aa_sz = max(5, int(round(1.0 * ppm)) | 1)
            k_aa = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_aa_sz, k_aa_sz))
            m_fin = m_fin | ((cv2.morphologyEx(m_fin.astype(np.uint8), cv2.MORPH_CLOSE, k_aa) > 0) & m_eval & (vis_z >= 0))
        if nested_lower_m.any():
            m_fin = m_fin & (~nested_lower_m)
        if ad_higher_near is not None and eff_svg_tz is not None:
            ext_higher = m_fin & (~m_eval) & (vis_z > eff_svg_tz) & ad_higher_near
            if ext_higher.any():
                m_fin = m_fin & (~ext_higher)
        if is_amodal_parent_hero and eff_svg_tz is not None:
            asm_child_zs_m = asm_children_by_svg_z.get(eff_svg_tz, set())
            if asm_child_zs_m:
                phys_back_m = svg_masks[eff_svg_tz] > 0
                ext_asm_hi = m_fin & (~m_eval) & np.isin(vis_z, sorted(asm_child_zs_m)) & (~phys_back_m)
                if ext_asm_hi.any():
                    m_fin = m_fin & (~ext_asm_hi)
        if (is_open_frame or hr.get("mask") is not None) and m_fin.any():
            sibling_disjoint = np.zeros((h, w), dtype=bool)
            for idx_o, (hr_o, m_o, _, _, _, _) in enumerate(hero_entries):
                if idx_o == idx_h:
                    continue
                if (not is_open_frame) and (hr_o.get("mask") is None or hr_o.get("target_z_idx") == hr.get("target_z_idx")):
                    continue
                if int((m_o & m_eval).sum()) < int(0.20 * min(int(m_o.sum()), intended_px)):
                    sibling_disjoint |= (m_o & (~m_eval))
            if sibling_disjoint.any():
                m_fin = m_fin & (~sibling_disjoint)

        # Check B: SEVERE_HERO_LOW_CONTRAST (non-lightbox)
        # Compare the outer 2.0 mm rim of the actual SVG hero silhouette (`m_fin`) against its true exterior
        # local background collar (`vis_z <= local_bg_z` outside `m_fin`) to avoid self-comparison artifacts.
        median_rim_de: Optional[float] = None
        low_contrast_frac: Optional[float] = None
        skip_occluded_amodal_rim = bool(
            is_amodal_parent_hero
            and eff_svg_tz is not None
            and int((m_eval & (vis_z == eff_svg_tz)).sum()) < 24
            and int((m_eval & (svg_masks[eff_svg_tz] > 0)).sum()) >= 24
        )
        if not is_lightbox and (not skip_occluded_amodal_rim) and int(m_fin.sum()) >= 24:
            # Exclude lower-z cutout/floor pixels (e.g. z=0 flame inside hero bbox) from the rim mask while
            # keeping ~m_fin excluded from vis_collar so cutout edges never self-compare (dE=0.0).
            m_fin_fg = m_fin & (vis_z > eff_vis_floor_z) & (~faithful_cutout_m)
            rim_hero = m_fin_fg if int(m_fin_fg.sum()) >= 24 else m_fin
            dil_fin = cv2.dilate(rim_hero.astype(np.uint8), kern_collar) > 0
            vis_collar = (
                dil_fin
                & (~m_fin)
                & (~other_heroes)
                & (~frame_bezel_mask)
                & (~banner_mask)
                & (vis_z >= 0)
                & (vis_z <= local_bg_z)
            )
            if is_amodal_parent_hero and eff_svg_tz is not None:
                asm_peers = asm_group_by_svg_z.get(eff_svg_tz, set())
                if asm_peers:
                    vis_collar_ext = vis_collar & (~np.isin(vis_z, sorted(asm_peers)))
                    if int(vis_collar_ext.sum()) >= 16:
                        vis_collar = vis_collar_ext
            if int(vis_collar.sum()) < 16:
                vis_collar = (
                    dil_fin
                    & (~m_fin)
                    & (~other_heroes)
                    & (~frame_bezel_mask)
                    & (~banner_mask)
                    & (vis_z >= 0)
                )
                if is_amodal_parent_hero and eff_svg_tz is not None:
                    asm_peers = asm_group_by_svg_z.get(eff_svg_tz, set())
                    if asm_peers:
                        vis_collar_ext2 = vis_collar & (~np.isin(vis_z, sorted(asm_peers)))
                        if int(vis_collar_ext2.sum()) >= 16:
                            vis_collar = vis_collar_ext2
            if int(vis_collar.sum()) < 16:
                vis_collar = c_bg
            median_rim_de, low_contrast_frac = _compute_rim_contrast_de(rim_hero, vis_collar, vis_lab, ppm)
            if median_rim_de is not None and low_contrast_frac is not None:
                eff_min_rim_de = (
                    22.0
                    if (faithful_cutout_m.any() and low_contrast_frac <= 0.05)
                    else HERO_MIN_LOCAL_CONTRAST_DE
                )
                if (
                    median_rim_de < eff_min_rim_de
                    or low_contrast_frac > HERO_MAX_LOW_CONTRAST_PERIM_FRAC
                ):
                    hero_defects.append(
                        SevereDefect(
                            code="SEVERE_HERO_LOW_CONTRAST",
                            category="hero_object",
                            target=name,
                            measured=round(median_rim_de, 2),
                            threshold=HERO_MIN_LOCAL_CONTRAST_DE,
                            message=(
                                f"Hero '{name}' blends into local background: median rim ΔE={median_rim_de:.1f} "
                                f"(< {HERO_MIN_LOCAL_CONTRAST_DE:.1f}) or low-contrast rim={low_contrast_frac:.0%} "
                                f"(> {HERO_MAX_LOW_CONTRAST_PERIM_FRAC:.0%})."
                            ),
                        )
                    )

        # Check C: SEVERE_HERO_COLOR_COLLAPSE (non-lightbox; skipped on explicit budget-compressed layer resumes)
        major_adapted_swatches = 0
        max_svg_color_share = 1.0
        if (not is_lightbox) and (not budget_compressed) and aligned_adapted_lab is not None and vis_px >= 24:
            z0_color_keep = intent_z0_m & (~fg_occ_m)
            ad_color_dom = (unocc_eval | z0_color_keep) if int((unocc_eval | z0_color_keep).sum()) >= 24 else m_eval
            svg_color_dom = (
                (unocc_eval | z0_color_keep)
                & ((vis_z > eff_vis_floor_z) | multi_layer_fg_m | faithful_cutout_m | faithful_higher_m | z0_color_keep)
                & (vis_z >= 0)
                & (~frame_bezel_mask)
                & (~banner_mask)
            )
            if int(svg_color_dom.sum()) < 24:
                svg_color_dom = m_vis
            major_adapted_swatches = _count_major_adapted_swatches(
                aligned_adapted_lab[ad_color_dom], plan_palette_labs, global_bg_lab, min_share=0.18
            )
            svg_z_vals = vis_z[svg_color_dom]
            svg_hex_counts: Dict[str, int] = {}
            u_z, u_cnt = np.unique(svg_z_vals, return_counts=True)
            for zv, cnt in zip(u_z.tolist(), u_cnt.tolist()):
                hx_z = svg_hexes[zv].upper() if 0 <= zv < len(svg_hexes) else f"Z{zv}"
                svg_hex_counts[hx_z] = svg_hex_counts.get(hx_z, 0) + int(cnt)
            max_svg_color_share = float(max(svg_hex_counts.values(), default=0)) / float(max(1, int(svg_color_dom.sum())))
            if major_adapted_swatches >= 2 and max_svg_color_share >= 0.92:
                # Monochromatic terrain/snow/sky surfaces and low-tonal-spread adapted regions (e.g. off-white vs
                # pale blush snow, ΔE <= 16.0) intentionally preserve a single crisp cardstock plane rather than
                # representing multi-part hero color collapse.
                norm_label = re.sub(r"[_\-]+", " ", f"{name} {hero_role}")
                is_terrain_surface = bool(_TERRAIN_SURFACE_HERO_RE.search(norm_label))
                ad_pts_lab = aligned_adapted_lab[ad_color_dom]
                p90_tonal_de = 999.0
                if len(ad_pts_lab) >= 16:
                    med_ad_lab = np.median(ad_pts_lab, axis=0)
                    p90_tonal_de = float(np.percentile(np.linalg.norm(ad_pts_lab - med_ad_lab[None, :], axis=-1), 90))
                if (not is_terrain_surface) and p90_tonal_de > 16.0:
                    hero_defects.append(
                        SevereDefect(
                            code="SEVERE_HERO_COLOR_COLLAPSE",
                            category="hero_object",
                            target=name,
                            measured=round(max_svg_color_share, 3),
                            threshold=0.92,
                            message=(
                                f"Hero '{name}' had {major_adapted_swatches} major cardstock colors in adapted artwork "
                                f"but collapsed to a single color ({max_svg_color_share:.0%}) in compiled SVG."
                            ),
                        )
                    )

        # Check D: SEVERE_HERO_GLOOPY_SHAPE
        # Start from canonical raw (m_eval, m_fin) silhouette metrics. For non-open-frame heroes where interior
        # cutout windows (backed solidly in m_fin) inflate raw HD95 or depress raw IoU while the closed outer
        # silhouette clearly aligns (closed IoU >= 0.78, solid >= threshold, non-spoked), measure closed outer silhouette.
        iou_raw = float((m_eval & m_fin).sum()) / float(max(1, (m_eval | m_fin).sum()))
        hd95_raw = _hausdorff_p95_mm(m_eval, m_fin, ppm)
        iou = iou_raw
        hd95 = hd95_raw
        circ_int, sol_int = _contour_circ_and_solidity(m_eval, ppm)
        circ_fin, sol_fin = _contour_circ_and_solidity(m_fin, ppm)
        spoked_collapse = (sol_int <= 0.65) and (sol_fin >= 0.88)
        if faithful_cutout_m.any() and m_fin.any():
            circ_fin_filled, _ = _contour_circ_and_solidity(binary_fill_holes(m_fin), ppm)
            circ_fin = max(circ_fin, circ_fin_filled)
            if iou >= 0.85 and hd95 <= HERO_MAX_HAUSDORFF_P95_MM and not spoked_collapse:
                circ_fin = max(circ_fin, circ_int)
        circ_ret = (circ_fin / circ_int) if circ_int > 1e-6 else 1.0
        sol_ret = (sol_fin / sol_int) if sol_int > 1e-6 else 1.0
        is_geom = (circ_int >= HERO_GEOM_CIRC_THRESHOLD) or bool(_GEOM_HERO_RE.search(name))

        if (
            (not is_open_frame)
            and (hd95_raw > HERO_MAX_HAUSDORFF_P95_MM or iou_raw < HERO_MIN_SHAPE_IOU)
            and m_eval.any()
            and m_fin.any()
            and vis_cov >= 0.85
            and recessed_hole_frac <= HERO_MAX_RECESSED_HOLE_FRAC
            and sol_ret >= HERO_MIN_SOLIDITY_RETENTION
            and (not spoked_collapse)
        ):
            k_cl_sz = max(5, int(round(2.5 * ppm)) | 1)
            kern_cl25 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_cl_sz, k_cl_sz))
            shape_eval = binary_fill_holes(
                m_eval | ((cv2.morphologyEx(m_eval.astype(np.uint8), cv2.MORPH_CLOSE, kern_cl25) > 0) & m_fin)
            )
            shape_fin = binary_fill_holes(m_fin)
            iou_cl = float((shape_eval & shape_fin).sum()) / float(max(1, (shape_eval | shape_fin).sum()))
            hd95_cl = _hausdorff_p95_mm(shape_eval, shape_fin, ppm)
            if iou_cl >= 0.78:
                iou = max(iou, iou_cl)
                hd95 = min(hd95, hd95_cl)
                if hd95 > HERO_MAX_HAUSDORFF_P95_MM and shape_eval.any() and shape_fin.any():
                    k3_ext = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
                    ba_f = shape_eval & (~(cv2.erode(shape_eval.astype(np.uint8), k3_ext) > 0))
                    bb_f = shape_fin & (~(cv2.erode(shape_fin.astype(np.uint8), k3_ext) > 0))
                    ba_ext = ba_f & (~shape_fin)
                    if int(ba_ext.sum()) >= 16 and bb_f.any():
                        dtb_ext = cv2.distanceTransform((~bb_f).astype(np.uint8), cv2.DIST_L2, 5) / max(1e-6, float(ppm))
                        dta_ext = cv2.distanceTransform((~ba_f).astype(np.uint8), cv2.DIST_L2, 5) / max(1e-6, float(ppm))
                        outer_hd95 = max(float(np.percentile(dtb_ext[ba_ext], 95)), float(np.percentile(dta_ext[bb_f], 95)))
                        if outer_hd95 <= HERO_MAX_HAUSDORFF_P95_MM:
                            hd95 = min(hd95, outer_hd95)

        if (
            is_amodal_parent_hero
            and eff_svg_tz is not None
            and (hd95 > HERO_MAX_HAUSDORFF_P95_MM or iou < HERO_MIN_SHAPE_IOU)
            and m_eval.any()
        ):
            phys_amodal = (
                (svg_masks[eff_svg_tz] > 0)
                & (~frame_bezel_mask)
                & (~banner_mask)
                & (cv2.dilate(m_eval.astype(np.uint8), kern_dil25) > 0)
            )
            if phys_amodal.any():
                # 1) Direct comparison when m_eval represents the amodal silhouette
                iou_phys = float((m_eval & phys_amodal).sum()) / float(max(1, (m_eval | phys_amodal).sum()))
                hd95_phys = _hausdorff_p95_mm(m_eval, phys_amodal, ppm)
                if iou_phys >= HERO_MIN_SHAPE_IOU and hd95_phys <= HERO_MAX_HAUSDORFF_P95_MM:
                    iou = max(iou, iou_phys)
                    hd95 = min(hd95, hd95_phys)
                elif fg_occ_m.any():
                    # 2) Unoccluded visible shape parity + verified solid backing behind assembly overlays
                    unocc_ev = m_eval & (~fg_occ_m)
                    unocc_fn = m_fin & (~fg_occ_m)
                    occ_backed_frac = float((fg_occ_m & phys_amodal).sum()) / float(max(1, int(fg_occ_m.sum())))
                    if occ_backed_frac >= 0.80 and int(unocc_ev.sum()) >= 24 and int(unocc_fn.sum()) >= 24:
                        iou_un = float((unocc_ev & unocc_fn).sum()) / float(max(1, (unocc_ev | unocc_fn).sum()))
                        hd95_un = _hausdorff_p95_mm(unocc_ev, unocc_fn, ppm)
                        if iou_un >= HERO_MIN_SHAPE_IOU and hd95_un <= HERO_MAX_HAUSDORFF_P95_MM:
                            iou = max(iou, iou_un)
                            hd95 = min(hd95, hd95_un)

        is_terrain_check_d = bool(_TERRAIN_SURFACE_HERO_RE.search(re.sub(r"[_\-]+", " ", f"{name} {hero_role}")))
        check_d_reasons: List[str] = []
        if not is_terrain_check_d:
            if iou < HERO_MIN_SHAPE_IOU:
                check_d_reasons.append(f"IoU={iou:.2f} < {HERO_MIN_SHAPE_IOU:.2f}")
            if hd95 > HERO_MAX_HAUSDORFF_P95_MM:
                check_d_reasons.append(f"HD95={hd95:.2f}mm > {HERO_MAX_HAUSDORFF_P95_MM:.2f}mm")
            if is_geom and circ_int >= HERO_GEOM_CIRC_THRESHOLD and circ_ret < HERO_MIN_CIRCULARITY_RETENTION:
                check_d_reasons.append(
                    f"circularity_retention={circ_ret:.2f} ({circ_int:.2f}->{circ_fin:.2f}) < {HERO_MIN_CIRCULARITY_RETENTION:.2f}"
                )
            if sol_int > 0.0 and sol_ret < HERO_MIN_SOLIDITY_RETENTION:
                check_d_reasons.append(
                    f"solidity_retention={sol_ret:.2f} ({sol_int:.2f}->{sol_fin:.2f}) < {HERO_MIN_SOLIDITY_RETENTION:.2f}"
                )
            if spoked_collapse:
                check_d_reasons.append(f"spoked_to_disc_collapse (solidity {sol_int:.2f}->{sol_fin:.2f})")

        if check_d_reasons:
            hero_defects.append(
                SevereDefect(
                    code="SEVERE_HERO_GLOOPY_SHAPE",
                    category="hero_object",
                    target=name,
                    measured=round(iou, 3),
                    threshold=HERO_MIN_SHAPE_IOU,
                    message=f"Hero '{name}' silhouette degraded into gloopy/warped shape: " + "; ".join(check_d_reasons) + ".",
                )
            )

        # Check F: Selective unoccluded per-layer SVG symmetry audit (never uses composite m_fin)
        sym_type, sym_angle, ad_sym_iou, sym_center = _classify_motif_symmetry(name, hero_role, m_eval)
        svg_sym_min_iou: Optional[float] = None
        sym_fail_layer_idx: Optional[int] = None
        is_organic_hero = bool(
            _ASYMMETRIC_ORGANIC_HERO_RE.search(re.sub(r"[_\-]+", " ", f"{name} {hero_role}"))
            and not _SYMMETRIC_GEOM_HERO_RE.search(re.sub(r"[_\-]+", " ", f"{name} {hero_role}"))
        )
        if sym_type in ("bilateral", "rotational") and sym_center is not None and not is_open_frame:
            sym_occ = frame_bezel_mask | banner_mask | fg_occ_m
            int_canvas_px = max(1, int(((~frame_bezel_mask) & (~banner_mask)).sum()))
            k_hroi_sz = max(5, int(round(4.0 * ppm)) | 1)
            hero_roi_sym = cv2.dilate(m_eval.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_hroi_sz, k_hroi_sz))) > 0
            for z_sym, m_sym_u8 in enumerate(svg_masks):
                if z_sym in frame_set or z_sym in banner_set or z_sym <= local_bg_z:
                    continue
                m_sym = m_sym_u8 > 0
                ov_px = int((m_sym & m_eval).sum())
                if ov_px < max(24, int(round(0.20 * float(intended_px)))):
                    continue
                if int(m_sym.sum()) >= int(round(0.75 * float(int_canvas_px))):
                    continue
                ext_px = int((m_sym & (~hero_roi_sym) & (~frame_bezel_mask) & (~banner_mask)).sum())
                in_roi_px = max(1, int((m_sym & hero_roi_sym).sum()))
                if float(ext_px) > 0.65 * float(in_roi_px):
                    continue
                m_sym_eval = (m_sym | faithful_cutout_m) if faithful_cutout_m.any() else m_sym
                sym_occ_layer = sym_occ
                if z_sym in amodal_completed_svg_zs:
                    sym_occ_layer = sym_occ.copy()
                    for z_hi_s in range(z_sym + 1, len(svg_masks)):
                        if z_hi_s not in frame_set and z_hi_s not in banner_set:
                            sym_occ_layer = sym_occ_layer | (svg_masks[z_hi_s] > 0)
                    m_sym_eval = m_sym_eval & (~sym_occ_layer)
                l_sym_iou = _evaluate_unoccluded_layer_symmetry(
                    m_sym_eval,
                    m_eval,
                    sym_type,
                    sym_angle,
                    sym_center[0],
                    sym_center[1],
                    sym_occ_layer,
                    ppm,
                )
                if l_sym_iou is not None and (svg_sym_min_iou is None or l_sym_iou < svg_sym_min_iou):
                    svg_sym_min_iou = float(l_sym_iou)
                    if l_sym_iou < HERO_MIN_MOTIF_SYMMETRY_IOU:
                        sym_fail_layer_idx = int(z_sym)
            if svg_sym_min_iou is not None and svg_sym_min_iou < HERO_MIN_MOTIF_SYMMETRY_IOU:
                hero_defects.append(
                    SevereDefect(
                        code="SEVERE_BROKEN_MOTIF_SYMMETRY",
                        category="symmetry",
                        target=name,
                        layer_idx=sym_fail_layer_idx,
                        measured=round(svg_sym_min_iou, 3),
                        threshold=HERO_MIN_MOTIF_SYMMETRY_IOU,
                        message=(
                            f"Symmetric {sym_type} motif '{name}' broke symmetry on SVG layer L{int(sym_fail_layer_idx or 0):02d}: "
                            f"unoccluded symmetry IoU={svg_sym_min_iou:.2f} (< {HERO_MIN_MOTIF_SYMMETRY_IOU:.2f}; "
                            f"adapted IoU={ad_sym_iou:.2f})."
                        ),
                    )
                )

        # Bug §12-C: Disconnected internal radial sub-motifs on higher L02+ layers inside non-organic heroes
        if (not is_organic_hero) and (not is_open_frame) and aligned_adapted_lab is not None:
            k_sub_roi_sz = max(5, int(round(4.0 * ppm)) | 1)
            kern_sub_roi = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sub_roi_sz, k_sub_roi_sz))
            int_canvas_sub = max(1, int(((~frame_bezel_mask) & (~banner_mask)).sum()))
            for z_sub in range(2, len(svg_masks)):
                if z_sub in frame_set or z_sub in banner_set or z_sub <= local_bg_z:
                    continue
                is_amodal_sub_layer = z_sub in amodal_completed_svg_zs
                m_sub_layer = (svg_masks[z_sub] > 0) & (~frame_bezel_mask) & (~banner_mask)
                if not (m_sub_layer & m_eval).any():
                    continue
                if int(m_sub_layer.sum()) >= int(round(0.55 * float(int_canvas_sub))):
                    continue
                higher_occ_sub = frame_bezel_mask | banner_mask
                for z_hi in range(z_sub + 1, len(svg_masks)):
                    if z_hi not in frame_set and z_hi not in banner_set:
                        higher_occ_sub = higher_occ_sub | (svg_masks[z_hi] > 0)
                hero_roi_sub = cv2.dilate(m_eval.astype(np.uint8), kern_sub_roi) > 0
                ad_z_match = np.linalg.norm(aligned_adapted_lab - svg_z_labs[z_sub][None, None, :], axis=-1) <= 26.0
                ad_z_match = ad_z_match & hero_roi_sub & (~frame_bezel_mask) & (~banner_mask)
                nc_ad, lbl_ad, _, _ = cv2.connectedComponentsWithStats(ad_z_match.astype(np.uint8))
                nc_sub, lbl_sub, st_sub, _ = cv2.connectedComponentsWithStats(m_sub_layer.astype(np.uint8))
                for cid_s in range(1, nc_sub):
                    area_s = int(st_sub[cid_s, cv2.CC_STAT_AREA])
                    if float(area_s) / (ppm * ppm) < 12.0 or area_s < 48:
                        continue
                    comp_m = lbl_sub == cid_s
                    if int((comp_m & m_eval).sum()) < int(round(0.50 * float(area_s))):
                        continue
                    if int((comp_m & organic_exempt_union).sum()) > int(round(0.25 * float(area_s))):
                        continue
                    # Keep adapted connected component(s) touching comp_m inside parent hero ROI
                    touch_ids = [
                        int(cid_a) for cid_a in np.unique(lbl_ad[comp_m]).tolist()
                        if cid_a > 0 and int(((lbl_ad == cid_a) & comp_m).sum()) >= 16
                    ]
                    if not touch_ids:
                        continue
                    ad_sub = np.isin(lbl_ad, touch_ids)
                    if int(ad_sub.sum()) < 48:
                        continue
                    sub_ang, sub_ad_iou, sub_ctr = _measure_rotational_dn_mask(ad_sub)
                    if sub_ang is None or sub_ctr is None:
                        continue
                    sub_svg_iou = _evaluate_unoccluded_layer_symmetry(
                        (comp_m & (~higher_occ_sub)) if is_amodal_sub_layer else comp_m,
                        ad_sub,
                        "rotational",
                        sub_ang,
                        sub_ctr[0],
                        sub_ctr[1],
                        higher_occ_sub,
                        ppm,
                    )
                    if sub_svg_iou is not None and (svg_sym_min_iou is None or sub_svg_iou < svg_sym_min_iou):
                        svg_sym_min_iou = float(sub_svg_iou)
                    if sub_svg_iou is not None and sub_svg_iou < HERO_MIN_MOTIF_SYMMETRY_IOU:
                        if not any(d.code == "SEVERE_BROKEN_MOTIF_SYMMETRY" and d.layer_idx == int(z_sub) for d in hero_defects):
                            hero_defects.append(
                                SevereDefect(
                                    code="SEVERE_BROKEN_MOTIF_SYMMETRY",
                                    category="symmetry",
                                    target=f"{name}:L{z_sub:02d}",
                                    layer_idx=int(z_sub),
                                    measured=round(sub_svg_iou, 3),
                                    threshold=HERO_MIN_MOTIF_SYMMETRY_IOU,
                                    message=(
                                        f"Internal radial sub-motif on layer L{z_sub:02d} inside '{name}' broke symmetry: "
                                        f"unoccluded symmetry IoU={sub_svg_iou:.2f} (< {HERO_MIN_MOTIF_SYMMETRY_IOU:.2f}; "
                                        f"adapted Dn IoU={sub_ad_iou:.2f})."
                                    ),
                                )
                            )
                        break

        defects.extend(hero_defects)
        per_hero_reports.append({
            "name": name,
            "passed": len(hero_defects) == 0,
            "local_bg_z": local_bg_z,
            "intended_area_mm2": round(intended_area_mm2, 2),
            "visible_area_mm2": round(vis_area_mm2, 2),
            "visible_coverage": round(vis_cov, 3),
            "recessed_hole_frac": round(recessed_hole_frac, 3),
            "largest_cc_share": round(largest_cc_share, 3),
            "median_rim_de": round(median_rim_de, 2) if median_rim_de is not None else None,
            "low_contrast_rim_frac": round(low_contrast_frac, 3) if low_contrast_frac is not None else None,
            "major_adapted_swatches": major_adapted_swatches,
            "max_svg_color_share": round(max_svg_color_share, 3),
            "iou": round(iou, 3),
            "hd95_mm": round(hd95, 2),
            "circ_intended": round(circ_int, 3),
            "circ_final": round(circ_fin, 3),
            "circ_retention": round(circ_ret, 3),
            "solidity_intended": round(sol_int, 3),
            "solidity_final": round(sol_fin, 3),
            "solidity_retention": round(sol_ret, 3),
            "symmetry_type": sym_type,
            "adapted_symmetry_iou": round(ad_sym_iou, 3),
            "svg_symmetry_iou": round(svg_sym_min_iou, 3) if svg_sym_min_iou is not None else None,
            "defect_codes": [d.code for d in hero_defects],
        })

    return {
        "applicable": True,
        "passed": len(defects) == 0,
        "heroes": per_hero_reports,
        "severe_defects": [d.to_dict() for d in defects],
    }
