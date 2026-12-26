"""Compiles Joy Xtra SVGs into sequential machine toolpath bytecode and executes swivel-blade kinematic, dynamic sheet-physics, and Design Space contract checks."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple, Union
import xml.etree.ElementTree as ET

import numpy as np
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import nearest_points, unary_union
from shapely.prepared import prep as shp_prep
from shapely.strtree import STRtree

from contracts import (
    BLADE_LIFTS_MAX,
    CUT_TIME_MAX_MIN,
    JOY_XTRA_FINE_PENS,
    JOY_XTRA_HARD_H_MM,
    JOY_XTRA_HARD_W_MM,
    JOY_XTRA_MAT_HEADROOM_WARN_MM,
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    MM_PER_PT,
    PUNCTUATION_MIN_DOT_AREA_MM2,
    SCALE_ERR_MAX_MM,
    STENCIL_MIN_DOT_APERTURE_AREA_MM2,
    STENCIL_MIN_DOT_APERTURE_DIAM_MM,
    STENCIL_MIN_WEB_GAP_MM,
    SVG_MAX_BYTES,
    TYPOGRAPHY_MIN_COUNTER_AREA_MM2,
    TYPOGRAPHY_MIN_COUNTER_WIDTH_MM,
    ToolpathOp,
    VM_BLADE_OFFSET_MM,
    VM_CONFETTI_FAIL_AREA_MM2,
    VM_CONFETTI_WARN_AREA_MM2,
    VM_DRAG_LOOP_MIN_RADIUS_MM,
    VM_DRAG_LOOP_MIN_SWEEP_DEG,
    VM_KERF_OVERLAP_DIST_MM,
    VM_KERF_OVERLAP_RUN_MM,
    VM_MICRO_STAB_MM,
    VM_PEEL_NECK_FAIL_MM,
    VM_PEEL_NECK_WARN_MM,
    VM_PEN_EDGE_INSET_WARN_MM,
    VM_PINHOLE_CORNER_DIST_MM,
    VM_PINHOLE_MAX_AREA_MM2,
    VM_PINHOLE_MIN_AREA_MM2,
    VM_PINHOLE_MIN_CIRC,
    VM_SEAM_CORNER_WARN_DEG,
    VM_SLIT_PROXIMITY_WARN_MM,
    VM_SLIVER_FAIL_WIDTH_MM,
    VM_SLIVER_WARN_WIDTH_MM,
    VM_SWIVEL_ACUTE_FAIL_DEG,
    VM_SWIVEL_ACUTE_WARN_DEG,
    VirtualCutFinding,
    VirtualCutReport,
    WasmAuditFn,
    estimate_cut_time_min,
    estimate_cut_time_min_raw,
    expected_text_component_spec,
)
from .audit_manufacturing_v7 import (
    AffineMat,
    IDENTITY_MAT,
    _arc_center_params,
    _cubic_len,
    _read_flag,
    _read_num,
    _svg_local_tag,
    apply_affine,
    collect_svg_cut_and_pen_groups,
    parse_svg_len_pt,
    parse_svg_viewbox,
)
from .svg_design_space_validator import validate_svg_design_space_import

_CRICUT_NS = "{http://developer.cricut.com/schemas/svg/v1}"
_OFFICIAL_PEN_HEXES = frozenset(h.upper() for _, h in JOY_XTRA_FINE_PENS)
_UNSUPPORTED_TRAP_TAGS = frozenset({
    "clippath",
    "mask",
    "filter",
    "pattern",
    "foreignobject",
    "text",
    "style",
})
_RENDER_SKIP_TAGS = frozenset({
    "defs",
    "clippath",
    "mask",
    "symbol",
    "pattern",
    "marker",
    "lineargradient",
    "radialgradient",
    "filter",
    "title",
    "desc",
    "metadata",
    "style",
})
_SHAPE_TAGS = frozenset({"path", "line", "polyline", "polygon", "rect", "circle", "ellipse"})
_SKIP_WS_RE = re.compile(r"[\s,]+")
_CMD_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]")
_HEX6_RE = re.compile(r"^#?([0-9A-Fa-f]{6})$")
_HEX3_RE = re.compile(r"^#?([0-9A-Fa-f]{3})$")
_PEN_ID_HEX_RE = re.compile(r"_Pen_#?([0-9A-Fa-f]{6})$", re.IGNORECASE)
_AUTO_MP_TAG_RE = re.compile(r"(?:^|_)(?:flatglue|text|letters)(?:_|$)", re.IGNORECASE)
_AUTO_SINGLE_TAG_RE = re.compile(r"(?:^|_)(?:foam|base|frame|led)(?:_|$)", re.IGNORECASE)
_STENCIL_ID_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil)(?:_|$)",
    re.IGNORECASE,
)
_EXPLICIT_TEXT_ID_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)
_TEXT_LAYER_ID_RE = re.compile(
    r"(?:^|_)(?:flatglue|bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)
_STYLE_DECL_RE = re.compile(r"([a-zA-Z_-]+)\s*:\s*([^;]+)")
_AUDIT_MJS_PATH = Path(__file__).resolve().parents[2] / "qa" / "wasm" / "audit_joy_xtra.mjs"

_ZERO_SEG_LEN_MM = 1e-4
_OPEN_SUBPATH_TOL_MM = 0.10
_PEN_NIB_TARGET_MM = 0.40
_PEN_NIB_TOL_MM = 0.005
_PEN_OFF_SHEET_TOL_MM = 0.25


def _is_text_layer_id(layer_id: str) -> bool:
    """Return True when a layer ID designates a flat-glued text, banner, greeting, or letter cut sheet."""
    lid = str(layer_id or "")
    if not lid:
        return False
    if _AUTO_SINGLE_TAG_RE.search(lid) and not _EXPLICIT_TEXT_ID_RE.search(lid):
        return False
    return bool(_TEXT_LAYER_ID_RE.search(lid))


@dataclass
class _PrimitiveMM:
    """Normalized LINE or CUBIC primitive in exact millimeter coordinates."""

    kind: str  # "LINE" | "CUBIC"
    coords: Tuple[float, ...]
    length_mm: float
    explicit: bool = True


@dataclass
class _SubpathMM:
    """Single compiled subpath (cut or pen) with exact millimeter primitives."""

    layer_id: str
    path_idx: int
    subpath_idx: int
    start_mm: Tuple[float, float]
    end_mm: Tuple[float, float]
    closed: bool
    primitives: List[_PrimitiveMM] = field(default_factory=list)
    fill_rule: str = "nonzero"


@dataclass
class _CompiledLayer:
    """Compiled cut layer metadata and ordered millimeter subpaths."""

    layer_idx: int
    layer_id: str
    fill_hex: str
    path_count: int
    enclosing_attached: bool
    subpaths: List[_SubpathMM] = field(default_factory=list)
    raw_paths: List[Tuple[ET.Element, AffineMat]] = field(default_factory=list)
    enclosing_pg: Optional[ET.Element] = None


@dataclass
class _CompiledPenLayer:
    """Compiled pen draw group metadata and millimeter subpaths."""

    pen_id: str
    host_id: str
    enclosing_pg: Optional[ET.Element]
    has_attached_graphic: bool
    has_draw_tag: bool
    stroke_hexes: List[str] = field(default_factory=list)
    stroke_widths_mm: List[Optional[float]] = field(default_factory=list)
    subpaths: List[_SubpathMM] = field(default_factory=list)


@dataclass
class _CompiledSVG:
    """Result of Stage A millimeter bytecode compilation."""

    svg_label: str
    svg_bytes: int
    header_w_mm: float
    header_h_mm: float
    vb_w_mm: float
    vb_h_mm: float
    header_scale_err_mm: float
    has_valid_viewbox: bool
    cut_layers: List[_CompiledLayer]
    pen_layers: List[_CompiledPenLayer]
    bytecode: List[ToolpathOp]
    duplicate_ids: List[str]
    hidden_cut_count: int
    hidden_pen_count: int
    trap_tags: List[Tuple[str, str]]
    transform_nodes: List[str]
    geom_bounds_mm: Optional[Tuple[float, float, float, float]]
    total_cut_mm: float
    total_pen_mm: float
    total_travel_mm: float
    total_plunges: int
    mats_est: int
    svg_text: str = ""


def _cricut_attr(el: Optional[ET.Element], name: str) -> str:
    """Read a namespaced cricut:* XML attribute stripping outer quotes."""
    if el is None:
        return ""
    raw = el.attrib.get(f"{_CRICUT_NS}{name}")
    if raw is None:
        suffix = f"}}{name}".lower()
        for k, v in el.attrib.items():
            if k.lower().endswith(suffix):
                raw = v
                break
    return (raw or "").strip().strip("'\"")


def _parse_inline_style_simple(style_str: Optional[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if not style_str:
        return out
    for m in _STYLE_DECL_RE.finditer(style_str):
        out[m.group(1).strip().lower()] = m.group(2).strip()
    return out


def _norm_hex(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    s = str(raw).strip()
    m6 = _HEX6_RE.match(s)
    if m6:
        return "#" + m6.group(1).upper()
    m3 = _HEX3_RE.match(s)
    if m3:
        return "#" + "".join(c * 2 for c in m3.group(1).upper())
    return None


def _wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def _iter_polygons(geom: Any) -> List[Polygon]:
    if geom is None or geom.is_empty:
        return []
    gt = geom.geom_type
    if gt == "Polygon":
        return [geom]
    if gt in ("MultiPolygon", "GeometryCollection"):
        out: List[Polygon] = []
        for g in getattr(geom, "geoms", ()):
            out.extend(_iter_polygons(g))
        return out
    return []


def _arc_to_cubics_local(
    x0: float,
    y0: float,
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    x1: float,
    y1: float,
) -> List[Tuple[float, float, float, float, float, float, float, float]]:
    """Convert an SVG elliptical arc in local SVG coords into <=90-deg cubic Bezier segments."""
    params = _arc_center_params(x0, y0, rx, ry, x_rot_deg, large_arc, sweep, x1, y1)
    if params is None:
        return []
    cx, cy, arx, ary, cos_p, sin_p, theta1, dtheta = params
    n_segs = max(1, int(math.ceil(abs(dtheta) / (0.5 * math.pi))))
    delta = dtheta / float(n_segs)
    alpha = (4.0 / 3.0) * math.tan(0.25 * delta)

    def _to_ellipse(ux: float, uy: float) -> Tuple[float, float]:
        ex = cx + cos_p * arx * ux - sin_p * ary * uy
        ey = cy + sin_p * arx * ux + cos_p * ary * uy
        return ex, ey

    cubics: List[Tuple[float, float, float, float, float, float, float, float]] = []
    for i in range(n_segs):
        t1 = theta1 + i * delta
        t2 = t1 + delta
        c1, s1 = math.cos(t1), math.sin(t1)
        c2, s2 = math.cos(t2), math.sin(t2)
        p0 = _to_ellipse(c1, s1) if i > 0 else (x0, y0)
        p1 = _to_ellipse(c1 - alpha * s1, s1 + alpha * c1)
        p2 = _to_ellipse(c2 + alpha * s2, s2 - alpha * c2)
        p3 = _to_ellipse(c2, s2) if i < n_segs - 1 else (x1, y1)
        cubics.append((p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1]))
    return cubics


def _parse_d_to_subpaths_mm(
    d: str,
    mat: AffineMat,
    *,
    layer_id: str,
    path_idx: int,
    start_subpath_idx: int,
    fill_rule: str = "nonzero",
) -> List[_SubpathMM]:
    """Parse all SVG path commands into normalized millimeter LINE/CUBIC subpaths preserving explicit zero-length ops."""
    if not d:
        return []

    def _to_mm(x: float, y: float) -> Tuple[float, float]:
        tx, ty = apply_affine(mat, x, y)
        return tx * MM_PER_PT, ty * MM_PER_PT

    subpaths: List[_SubpathMM] = []
    cur_prims: List[_PrimitiveMM] = []
    cur_start_mm: Optional[Tuple[float, float]] = None
    has_subpath = False
    cx = cy = sx = sy = 0.0
    last_c2x = last_c2y = 0.0
    last_qx = last_qy = 0.0
    cmd = ""
    prev_cmd = ""
    pos = 0
    n = len(d)
    sp_idx = start_subpath_idx

    def _flush(closed: bool) -> None:
        nonlocal cur_prims, cur_start_mm, has_subpath, sp_idx
        if not has_subpath:
            return
        start_pt = cur_start_mm if cur_start_mm is not None else _to_mm(sx, sy)
        end_pt = start_pt if closed else _to_mm(cx, cy)
        subpaths.append(
            _SubpathMM(
                layer_id=layer_id,
                path_idx=path_idx,
                subpath_idx=sp_idx,
                start_mm=start_pt,
                end_mm=end_pt,
                closed=closed,
                primitives=cur_prims,
                fill_rule=fill_rule,
            )
        )
        sp_idx += 1
        cur_prims = []
        cur_start_mm = None
        has_subpath = False

    def _ensure_open() -> None:
        nonlocal has_subpath, cur_start_mm
        if not has_subpath:
            has_subpath = True
            cur_start_mm = _to_mm(cx, cy)

    def _emit_line(x0: float, y0: float, x1: float, y1: float, explicit: bool = True) -> None:
        mx0, my0 = _to_mm(x0, y0)
        mx1, my1 = _to_mm(x1, y1)
        seg_len = math.hypot(mx1 - mx0, my1 - my0)
        cur_prims.append(_PrimitiveMM("LINE", (mx0, my0, mx1, my1), seg_len, explicit=explicit))

    def _emit_cubic(
        x0: float, y0: float, x1: float, y1: float, x2: float, y2: float, x3: float, y3: float, explicit: bool = True
    ) -> None:
        mx0, my0 = _to_mm(x0, y0)
        mx1, my1 = _to_mm(x1, y1)
        mx2, my2 = _to_mm(x2, y2)
        mx3, my3 = _to_mm(x3, y3)
        seg_len = _cubic_len(mx0, my0, mx1, my1, mx2, my2, mx3, my3)
        cur_prims.append(
            _PrimitiveMM("CUBIC", (mx0, my0, mx1, my1, mx2, my2, mx3, my3), seg_len, explicit=explicit)
        )

    while pos < n:
        m_ws = _SKIP_WS_RE.match(d, pos)
        if m_ws:
            pos = m_ws.end()
            if pos >= n:
                break
        m_cmd = _CMD_RE.match(d, pos)
        if m_cmd:
            cmd = m_cmd.group(0)
            pos = m_cmd.end()
            if cmd in ("Z", "z"):
                if has_subpath:
                    mx_c, my_c = _to_mm(cx, cy)
                    mx_s, my_s = _to_mm(sx, sy)
                    if math.hypot(mx_s - mx_c, my_s - my_c) > _ZERO_SEG_LEN_MM:
                        _emit_line(cx, cy, sx, sy, explicit=False)
                    _flush(closed=True)
                cx, cy = sx, sy
                prev_cmd = cmd
                cmd = ""
            continue
        if not cmd:
            pos += 1
            continue

        if cmd in ("M", "m"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            nx, ny = (vx, vy) if cmd == "M" else (cx + vx, cy + vy)
            if has_subpath:
                _flush(closed=False)
            cx = sx = nx
            cy = sy = ny
            has_subpath = True
            cur_start_mm = _to_mm(cx, cy)
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            _ensure_open()
            nx, ny = (vx, vy) if cmd == "L" else (cx + vx, cy + vy)
            _emit_line(cx, cy, nx, ny, explicit=True)
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            vx, pos = r0
            _ensure_open()
            nx = vx if cmd == "H" else cx + vx
            _emit_line(cx, cy, nx, cy, explicit=True)
            cx = nx
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            vy, pos = r0
            _ensure_open()
            ny = vy if cmd == "V" else cy + vy
            _emit_line(cx, cy, cx, ny, explicit=True)
            cy = ny
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            vals = []
            cur_p = pos
            for _ in range(6):
                r = _read_num(d, cur_p)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur_p = r[1]
            if not vals:
                break
            pos = cur_p
            _ensure_open()
            x1, y1, x2, y2, nx, ny = vals
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                nx += cx
                ny += cy
            _emit_cubic(cx, cy, x1, y1, x2, y2, nx, ny, explicit=True)
            last_c2x, last_c2y = x2, y2
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            vals = []
            cur_p = pos
            for _ in range(4):
                r = _read_num(d, cur_p)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur_p = r[1]
            if not vals:
                break
            pos = cur_p
            _ensure_open()
            x2, y2, nx, ny = vals
            if cmd == "s":
                x2 += cx
                y2 += cy
                nx += cx
                ny += cy
            if prev_cmd in ("C", "c", "S", "s"):
                x1, y1 = 2.0 * cx - last_c2x, 2.0 * cy - last_c2y
            else:
                x1, y1 = cx, cy
            _emit_cubic(cx, cy, x1, y1, x2, y2, nx, ny, explicit=True)
            last_c2x, last_c2y = x2, y2
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            vals = []
            cur_p = pos
            for _ in range(4):
                r = _read_num(d, cur_p)
                if r is None:
                    vals = []
                    break
                vals.append(r[0])
                cur_p = r[1]
            if not vals:
                break
            pos = cur_p
            _ensure_open()
            qx, qy, nx, ny = vals
            if cmd == "q":
                qx += cx
                qy += cy
                nx += cx
                ny += cy
            c1x = cx + (2.0 / 3.0) * (qx - cx)
            c1y = cy + (2.0 / 3.0) * (qy - cy)
            c2x = nx + (2.0 / 3.0) * (qx - nx)
            c2y = ny + (2.0 / 3.0) * (qy - ny)
            _emit_cubic(cx, cy, c1x, c1y, c2x, c2y, nx, ny, explicit=True)
            last_qx, last_qy = qx, qy
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            r0 = _read_num(d, pos)
            if r0 is None:
                break
            r1 = _read_num(d, r0[1])
            if r1 is None:
                break
            vx, vy, pos = r0[0], r1[0], r1[1]
            _ensure_open()
            nx, ny = (vx, vy) if cmd == "T" else (cx + vx, cy + vy)
            if prev_cmd in ("Q", "q", "T", "t"):
                qx, qy = 2.0 * cx - last_qx, 2.0 * cy - last_qy
            else:
                qx, qy = cx, cy
            c1x = cx + (2.0 / 3.0) * (qx - cx)
            c1y = cy + (2.0 / 3.0) * (qy - cy)
            c2x = nx + (2.0 / 3.0) * (qx - nx)
            c2y = ny + (2.0 / 3.0) * (qy - ny)
            _emit_cubic(cx, cy, c1x, c1y, c2x, c2y, nx, ny, explicit=True)
            last_qx, last_qy = qx, qy
            cx, cy = nx, ny
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            r_rx = _read_num(d, pos)
            if r_rx is None:
                break
            r_ry = _read_num(d, r_rx[1])
            if r_ry is None:
                break
            r_rot = _read_num(d, r_ry[1])
            if r_rot is None:
                break
            r_fa = _read_flag(d, r_rot[1])
            if r_fa is None:
                break
            r_fs = _read_flag(d, r_fa[1])
            if r_fs is None:
                break
            r_x = _read_num(d, r_fs[1])
            if r_x is None:
                break
            r_y = _read_num(d, r_x[1])
            if r_y is None:
                break
            pos = r_y[1]
            _ensure_open()
            nx, ny = (r_x[0], r_y[0]) if cmd == "A" else (cx + r_x[0], cy + r_y[0])
            cubics = _arc_to_cubics_local(cx, cy, r_rx[0], r_ry[0], r_rot[0], r_fa[0], r_fs[0], nx, ny)
            if not cubics:
                _emit_line(cx, cy, nx, ny, explicit=True)
            else:
                for c_args in cubics:
                    _emit_cubic(*c_args, explicit=True)
            cx, cy = nx, ny
            prev_cmd = cmd
        else:
            pos += 1

    if has_subpath:
        _flush(closed=False)
    return subpaths


def _eval_cubic_samples(
    coords: Tuple[float, ...],
    n_steps: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate cubic Bezier (x, y, x', y', x'', y'') at n_steps+1 uniform t samples."""
    x0, y0, x1, y1, x2, y2, x3, y3 = coords
    t = np.linspace(0.0, 1.0, max(2, int(n_steps)) + 1, dtype=np.float64)
    u = 1.0 - t
    u2 = u * u
    t2 = t * t
    xs = (u2 * u) * x0 + (3.0 * u2 * t) * x1 + (3.0 * u * t2) * x2 + (t2 * t) * x3
    ys = (u2 * u) * y0 + (3.0 * u2 * t) * y1 + (3.0 * u * t2) * y2 + (t2 * t) * y3
    dx = 3.0 * (u2 * (x1 - x0) + 2.0 * u * t * (x2 - x1) + t2 * (x3 - x2))
    dy = 3.0 * (u2 * (y1 - y0) + 2.0 * u * t * (y2 - y1) + t2 * (y3 - y2))
    ddx = 6.0 * (u * (x2 - 2.0 * x1 + x0) + t * (x3 - 2.0 * x2 + x1))
    ddy = 6.0 * (u * (y2 - 2.0 * y1 + y0) + t * (y3 - 2.0 * y2 + y1))
    return xs, ys, dx, dy, ddx, ddy


def _sample_subpath_polyline_mm(sp: _SubpathMM, cubic_step_mm: float = 0.18) -> List[Tuple[float, float]]:
    """Sample a compiled subpath into millimeter polyline vertices."""
    pts: List[Tuple[float, float]] = [sp.start_mm]
    for prim in sp.primitives:
        if prim.length_mm < _ZERO_SEG_LEN_MM:
            continue
        if prim.kind == "LINE":
            pts.append((prim.coords[2], prim.coords[3]))
        else:
            n_st = max(4, min(64, int(math.ceil(prim.length_mm / max(0.05, cubic_step_mm)))))
            xs, ys, _, _, _, _ = _eval_cubic_samples(prim.coords, n_st)
            for xi, yi in zip(xs[1:], ys[1:]):
                pts.append((float(xi), float(yi)))
    return pts


def _prim_start_tangent(prim: _PrimitiveMM) -> Optional[Tuple[float, float]]:
    """Return unit start tangent vector of a LINE or CUBIC primitive with degenerate-handle fallback."""
    if prim.kind == "LINE":
        dx = prim.coords[2] - prim.coords[0]
        dy = prim.coords[3] - prim.coords[1]
        mag = math.hypot(dx, dy)
        return (dx / mag, dy / mag) if mag > 1e-9 else None
    x0, y0, x1, y1, x2, y2, x3, y3 = prim.coords
    for dx, dy in (
        (3.0 * (x1 - x0), 3.0 * (y1 - y0)),
        (6.0 * (x2 - x0), 6.0 * (y2 - y0)),
        (x3 - x0, y3 - y0),
    ):
        mag = math.hypot(dx, dy)
        if mag > 1e-6:
            return (dx / mag, dy / mag)
    return None


def _prim_end_tangent(prim: _PrimitiveMM) -> Optional[Tuple[float, float]]:
    """Return unit end tangent vector of a LINE or CUBIC primitive with degenerate-handle fallback."""
    if prim.kind == "LINE":
        dx = prim.coords[2] - prim.coords[0]
        dy = prim.coords[3] - prim.coords[1]
        mag = math.hypot(dx, dy)
        return (dx / mag, dy / mag) if mag > 1e-9 else None
    x0, y0, x1, y1, x2, y2, x3, y3 = prim.coords
    for dx, dy in (
        (3.0 * (x3 - x2), 3.0 * (y3 - y2)),
        (6.0 * (x3 - x1), 6.0 * (y3 - y1)),
        (x3 - x0, y3 - y0),
    ):
        mag = math.hypot(dx, dy)
        if mag > 1e-6:
            return (dx / mag, dy / mag)
    return None


def _interior_corner_deg(t_in: Tuple[float, float], t_out: Tuple[float, float]) -> float:
    """Return interior corner angle in [0, 180] deg between incoming tangent t_in and outgoing t_out."""
    dot = max(-1.0, min(1.0, (-t_in[0]) * t_out[0] + (-t_in[1]) * t_out[1]))
    return math.degrees(math.acos(dot))


def _scan_raw_xml_traps_and_pen_meta(
    root: ET.Element,
) -> Tuple[
    List[Tuple[str, str]],
    List[str],
    Dict[ET.Element, Optional[ET.Element]],
    Dict[str, ET.Element],
    Dict[str, Dict[str, Any]],
]:
    """Scan raw XML tree for unsupported traps, raw transforms, parent links, and raw pen stroke attributes."""
    traps: List[Tuple[str, str]] = []
    transform_nodes: List[str] = []
    parent_map: Dict[ET.Element, Optional[ET.Element]] = {root: None}
    id_to_el: Dict[str, ET.Element] = {}
    pen_raw_meta: Dict[str, Dict[str, Any]] = {}

    def _walk(
        el: ET.Element,
        in_skip: bool,
        in_pen_id: Optional[str],
        inh_stroke: str,
        inh_sw: str,
        in_attached: bool,
        anc_draw_op: bool,
    ) -> None:
        tag = _svg_local_tag(el)
        el_id = (el.attrib.get("id") or "").strip()
        if el_id and el_id not in id_to_el:
            id_to_el[el_id] = el

        if tag in _UNSUPPORTED_TRAP_TAGS:
            traps.append((tag, el_id or tag))
        for trap_attr in ("clip-path", "mask", "filter"):
            if (el.attrib.get(trap_attr) or "").strip():
                traps.append((f"attr:{trap_attr}", el_id or tag))

        next_skip = in_skip or (tag in _RENDER_SKIP_TAGS)
        if (not next_skip) and (el.attrib.get("transform") or "").strip():
            transform_nodes.append(el_id or tag)

        style_map = _parse_inline_style_simple(el.attrib.get("style"))
        cur_stroke = (style_map.get("stroke") or el.attrib.get("stroke") or inh_stroke).strip()
        cur_sw = (style_map.get("stroke-width") or el.attrib.get("stroke-width") or inh_sw).strip()
        cur_attached = in_attached or (_cricut_attr(el, "graphicContainerSubtypeName") == "AttachedGraphic")
        op = (el.attrib.get("data-operation") or "").strip().lower()
        cur_draw_op = anc_draw_op or (op == "draw") or (_cricut_attr(el, "layerOutputType").lower() == "draw")

        is_pen_node = (op == "draw") or ("_Pen_" in el_id and not el_id.endswith("_PenGroup"))
        cur_pen_id = el_id if (is_pen_node and el_id) else (in_pen_id if in_pen_id else (f"__anon_pen_{id(el)}" if is_pen_node else None))
        if cur_pen_id and cur_pen_id not in pen_raw_meta and (not next_skip):
            pen_raw_meta[cur_pen_id] = {
                "has_attached": cur_attached,
                "has_draw_tag": cur_draw_op,
                "strokes": [],
                "stroke_widths_mm": [],
            }

        if cur_pen_id and (not next_skip):
            info = pen_raw_meta[cur_pen_id]
            if cur_attached:
                info["has_attached"] = True
            if cur_draw_op:
                info["has_draw_tag"] = True
            if tag in _SHAPE_TAGS:
                hx = _norm_hex(cur_stroke) or _norm_hex(_cricut_attr(el, "layerFillColorOriginal"))
                if hx is None:
                    m_hex = _PEN_ID_HEX_RE.search(cur_pen_id)
                    if m_hex:
                        hx = "#" + m_hex.group(1).upper()
                info["strokes"].append(hx or cur_stroke or "")
                sw_mm = parse_svg_len_pt(cur_sw) * MM_PER_PT if cur_sw else None
                info["stroke_widths_mm"].append(sw_mm)
                if _cricut_attr(el, "layerOutputType").lower() == "draw":
                    info["has_draw_tag"] = True

        for ch in el:
            parent_map[ch] = el
            _walk(ch, next_skip, cur_pen_id, cur_stroke, cur_sw, cur_attached, cur_draw_op)

    _walk(root, False, None, "", "", False, False)
    return traps, transform_nodes, parent_map, id_to_el, pen_raw_meta


def _has_attached_ancestor(el: Optional[ET.Element], parent_map: Dict[ET.Element, Optional[ET.Element]]) -> bool:
    cur = el
    while cur is not None:
        if _cricut_attr(cur, "graphicContainerSubtypeName") == "AttachedGraphic":
            return True
        cur = parent_map.get(cur)
    return False


def compile_svg_to_bytecode(svg_input: Union[str, Path]) -> Tuple[Optional[_CompiledSVG], List[VirtualCutFinding]]:
    """Stage A: Compile an SVG file path or XML string into millimeter ToolpathOp bytecode and structured layers."""
    findings: List[VirtualCutFinding] = []
    if isinstance(svg_input, str) and svg_input.lstrip().startswith("<"):
        svg_text = svg_input
        svg_label = "<inline_svg>"
    else:
        p = Path(svg_input)
        svg_label = str(p)
        if not p.is_file():
            findings.append(
                VirtualCutFinding(
                    code="VM_SVG_MISSING",
                    severity="ERROR",
                    check_group="4_design_space_contract",
                    layer_id="SVG",
                    message=f"SVG file does not exist: {svg_label}",
                )
            )
            return None, findings
        svg_text = p.read_text(encoding="utf-8")

    svg_bytes = len(svg_text.encode("utf-8"))
    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        findings.append(
            VirtualCutFinding(
                code="VM_SVG_PARSE_ERROR",
                severity="ERROR",
                check_group="4_design_space_contract",
                layer_id="SVG",
                message=f"Malformed SVG XML: {exc}",
            )
        )
        return None, findings

    vb = parse_svg_viewbox(root)
    has_valid_vb = vb is not None
    w_pt_attr = parse_svg_len_pt(root.attrib.get("width"))
    h_pt_attr = parse_svg_len_pt(root.attrib.get("height"))
    if vb is not None:
        vb_x, vb_y, vb_w_pt, vb_h_pt = vb
    else:
        vb_x, vb_y = 0.0, 0.0
        vb_w_pt, vb_h_pt = w_pt_attr, h_pt_attr

    vb_w_mm = vb_w_pt * MM_PER_PT
    vb_h_mm = vb_h_pt * MM_PER_PT
    header_w_mm = (w_pt_attr * MM_PER_PT) if w_pt_attr > 0.0 else vb_w_mm
    header_h_mm = (h_pt_attr * MM_PER_PT) if h_pt_attr > 0.0 else vb_h_mm

    if has_valid_vb and w_pt_attr > 0.0 and h_pt_attr > 0.0:
        header_scale_err_mm = max(abs(header_w_mm - vb_w_mm), abs(header_h_mm - vb_h_mm))
    else:
        header_scale_err_mm = 999.0 if (vb_w_mm <= 0.0 or vb_h_mm <= 0.0) else 0.0

    traps, transform_nodes, parent_map, id_to_el, pen_raw_meta = _scan_raw_xml_traps_and_pen_meta(root)
    vb_mat: AffineMat = (1.0, 0.0, 0.0, 1.0, -vb_x, -vb_y)
    svg_struct = collect_svg_cut_and_pen_groups(root, base_mat=vb_mat)

    cut_entries = svg_struct["cut_entries"]
    pen_entries = svg_struct["pen_entries"]

    compiled_cuts: List[_CompiledLayer] = []
    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf

    def _update_bounds(x: float, y: float) -> None:
        nonlocal min_x, min_y, max_x, max_y
        if x < min_x:
            min_x = x
        if y < min_y:
            min_y = y
        if x > max_x:
            max_x = x
        if y > max_y:
            max_y = y

    def _update_subpath_bounds(sp: _SubpathMM) -> None:
        _update_bounds(sp.start_mm[0], sp.start_mm[1])
        for prim in sp.primitives:
            if prim.kind == "LINE":
                _update_bounds(prim.coords[0], prim.coords[1])
                _update_bounds(prim.coords[2], prim.coords[3])
            else:
                xs, ys, _, _, _, _ = _eval_cubic_samples(prim.coords, 16)
                _update_bounds(float(xs.min()), float(ys.min()))
                _update_bounds(float(xs.max()), float(ys.max()))

    for idx_l, (gid, shapes, enc_pg) in enumerate(cut_entries):
        fill_hex = "#808080"
        subpaths: List[_SubpathMM] = []
        sp_counter = 0
        for p_idx, (el, mat) in enumerate(shapes):
            hx = _norm_hex(el.attrib.get("fill"))
            if hx and fill_hex == "#808080":
                fill_hex = hx
            fr = (el.attrib.get("fill-rule") or "nonzero").strip().lower()
            sps = _parse_d_to_subpaths_mm(
                el.attrib.get("d", ""),
                mat,
                layer_id=gid,
                path_idx=p_idx,
                start_subpath_idx=sp_counter,
                fill_rule=fr,
            )
            sp_counter += len(sps)
            for sp in sps:
                _update_subpath_bounds(sp)
                subpaths.append(sp)
        g_el = id_to_el.get(gid)
        attached = _has_attached_ancestor(enc_pg or g_el, parent_map)
        compiled_cuts.append(
            _CompiledLayer(
                layer_idx=idx_l,
                layer_id=gid,
                fill_hex=fill_hex,
                path_count=len(shapes),
                enclosing_attached=attached,
                subpaths=subpaths,
                raw_paths=list(shapes),
                enclosing_pg=enc_pg,
            )
        )

    compiled_pens: List[_CompiledPenLayer] = []
    for pen_gid, host_id, p_shapes, enc_pg in pen_entries:
        raw_info = pen_raw_meta.get(pen_gid, {})
        g_el = id_to_el.get(pen_gid)
        has_att = bool(raw_info.get("has_attached")) or _has_attached_ancestor(enc_pg or g_el, parent_map)
        has_draw = bool(raw_info.get("has_draw_tag"))
        stroke_hexes = list(raw_info.get("strokes") or [])
        stroke_widths = list(raw_info.get("stroke_widths_mm") or [])
        subpaths_p: List[_SubpathMM] = []
        sp_counter = 0
        for p_idx, (el, mat) in enumerate(p_shapes):
            if not stroke_hexes:
                hx = _norm_hex(el.attrib.get("stroke")) or _norm_hex(_cricut_attr(el, "layerFillColorOriginal"))
                if hx is None:
                    m_h = _PEN_ID_HEX_RE.search(pen_gid)
                    if m_h:
                        hx = "#" + m_h.group(1).upper()
                stroke_hexes.append(hx or "")
            if not stroke_widths:
                raw_sw = el.attrib.get("stroke-width")
                stroke_widths.append(parse_svg_len_pt(raw_sw) * MM_PER_PT if raw_sw else None)
            if _cricut_attr(el, "layerOutputType").lower() == "draw":
                has_draw = True
            sps = _parse_d_to_subpaths_mm(
                el.attrib.get("d", ""),
                mat,
                layer_id=pen_gid or f"pen_{len(compiled_pens)}",
                path_idx=p_idx,
                start_subpath_idx=sp_counter,
                fill_rule="nonzero",
            )
            sp_counter += len(sps)
            for sp in sps:
                _update_subpath_bounds(sp)
                subpaths_p.append(sp)
        compiled_pens.append(
            _CompiledPenLayer(
                pen_id=pen_gid or f"pen_{len(compiled_pens)}",
                host_id=host_id,
                enclosing_pg=enc_pg,
                has_attached_graphic=has_att,
                has_draw_tag=has_draw,
                stroke_hexes=stroke_hexes,
                stroke_widths_mm=stroke_widths,
                subpaths=subpaths_p,
            )
        )

    # Emit Joy Xtra ToolpathOp bytecode grouped by mat (cut fill color): PEN before BLADE per paired sheet -> EJECT_MAT
    pens_by_host: Dict[Tuple[Optional[int], str], List[_CompiledPenLayer]] = {}
    orphan_pens: List[_CompiledPenLayer] = []
    cut_keys = {(id(cl.enclosing_pg) if cl.enclosing_pg is not None else None, cl.layer_id) for cl in compiled_cuts}
    cut_ids = {cl.layer_id for cl in compiled_cuts}
    for pl in compiled_pens:
        pg_key = (id(pl.enclosing_pg) if pl.enclosing_pg is not None else None, pl.host_id)
        if pg_key in cut_keys:
            pens_by_host.setdefault(pg_key, []).append(pl)
        elif pl.host_id in cut_ids:
            pens_by_host.setdefault((None, pl.host_id), []).append(pl)
        else:
            orphan_pens.append(pl)

    mat_order: List[str] = []
    layers_by_mat: Dict[str, List[_CompiledLayer]] = {}
    for cl in compiled_cuts:
        if cl.fill_hex not in layers_by_mat:
            mat_order.append(cl.fill_hex)
            layers_by_mat[cl.fill_hex] = []
        layers_by_mat[cl.fill_hex].append(cl)

    bytecode: List[ToolpathOp] = []
    total_cut_mm = 0.0
    total_pen_mm = 0.0
    total_travel_mm = 0.0
    total_plunges = 0

    def _emit_subpaths(sps: List[_SubpathMM], is_pen: bool, head: List[float]) -> None:
        nonlocal total_cut_mm, total_pen_mm, total_travel_mm, total_plunges
        for sp in sps:
            if not sp.primitives:
                continue
            sx_m, sy_m = sp.start_mm
            travel = math.hypot(sx_m - head[0], sy_m - head[1])
            total_travel_mm += travel
            bytecode.append(ToolpathOp("MOVE_UP", sp.layer_id, sp.subpath_idx, (round(sx_m, 4), round(sy_m, 4))))
            bytecode.append(ToolpathOp("PLUNGE", sp.layer_id, sp.subpath_idx, (round(sx_m, 4), round(sy_m, 4))))
            total_plunges += 1
            for prim in sp.primitives:
                if is_pen:
                    op_name = "DRAW_PEN_LINE" if prim.kind == "LINE" else "DRAW_PEN_CUBIC"
                    total_pen_mm += prim.length_mm
                else:
                    op_name = "DRAG_CUT_LINE" if prim.kind == "LINE" else "DRAG_CUT_CUBIC"
                    total_cut_mm += prim.length_mm
                bytecode.append(
                    ToolpathOp(
                        op_name,
                        sp.layer_id,
                        sp.subpath_idx,
                        tuple(round(v, 4) for v in prim.coords),
                    )
                )
            ex_m, ey_m = sp.end_mm
            bytecode.append(ToolpathOp("LIFT", sp.layer_id, sp.subpath_idx, (round(ex_m, 4), round(ey_m, 4))))
            head[0], head[1] = ex_m, ey_m

    for mat_idx, color_hex in enumerate(mat_order):
        head_pos = [0.0, 0.0]
        for cl in layers_by_mat[color_hex]:
            pg_key = (id(cl.enclosing_pg) if cl.enclosing_pg is not None else None, cl.layer_id)
            paired_pens = pens_by_host.get(pg_key, []) + (
                pens_by_host.get((None, cl.layer_id), []) if pg_key[0] is not None else []
            )
            for pl in paired_pens:
                p_hex = (pl.stroke_hexes[0] if pl.stroke_hexes else "#000101") or "#000101"
                p_w = pl.stroke_widths_mm[0] if (pl.stroke_widths_mm and pl.stroke_widths_mm[0] is not None) else _PEN_NIB_TARGET_MM
                bytecode.append(
                    ToolpathOp(
                        "SELECT_TOOL",
                        pl.pen_id,
                        -1,
                        (),
                        (("tool", "PEN"), ("color", p_hex), ("width_mm", round(float(p_w), 4))),
                    )
                )
                _emit_subpaths(pl.subpaths, is_pen=True, head=head_pos)
            bytecode.append(
                ToolpathOp(
                    "SELECT_TOOL",
                    cl.layer_id,
                    -1,
                    (),
                    (("tool", "BLADE"), ("color", cl.fill_hex), ("width_mm", VM_BLADE_OFFSET_MM)),
                )
            )
            _emit_subpaths(cl.subpaths, is_pen=False, head=head_pos)
        bytecode.append(
            ToolpathOp(
                "EJECT_MAT",
                f"mat_{mat_idx}",
                -1,
                (),
                (("mat_idx", mat_idx), ("color", color_hex)),
            )
        )

    if orphan_pens:
        head_pos = [0.0, 0.0]
        for pl in orphan_pens:
            p_hex = (pl.stroke_hexes[0] if pl.stroke_hexes else "#000101") or "#000101"
            p_w = pl.stroke_widths_mm[0] if (pl.stroke_widths_mm and pl.stroke_widths_mm[0] is not None) else _PEN_NIB_TARGET_MM
            bytecode.append(
                ToolpathOp(
                    "SELECT_TOOL",
                    pl.pen_id,
                    -1,
                    (),
                    (("tool", "PEN"), ("color", p_hex), ("width_mm", round(float(p_w), 4))),
                )
            )
            _emit_subpaths(pl.subpaths, is_pen=True, head=head_pos)

    geom_bounds = (min_x, min_y, max_x, max_y) if math.isfinite(min_x) else None
    compiled = _CompiledSVG(
        svg_label=svg_label,
        svg_bytes=svg_bytes,
        header_w_mm=header_w_mm,
        header_h_mm=header_h_mm,
        vb_w_mm=vb_w_mm,
        vb_h_mm=vb_h_mm,
        header_scale_err_mm=header_scale_err_mm,
        has_valid_viewbox=has_valid_vb,
        cut_layers=compiled_cuts,
        pen_layers=compiled_pens,
        bytecode=bytecode,
        duplicate_ids=list(svg_struct["duplicate_ids"]),
        hidden_cut_count=int(svg_struct.get("hidden_cut_count", 0)),
        hidden_pen_count=int(svg_struct.get("hidden_pen_count", 0)),
        trap_tags=traps,
        transform_nodes=transform_nodes,
        geom_bounds_mm=geom_bounds,
        total_cut_mm=total_cut_mm,
        total_pen_mm=total_pen_mm,
        total_travel_mm=total_travel_mm,
        total_plunges=total_plunges,
        mats_est=max(1, len(mat_order)) if compiled_cuts else 0,
        svg_text=svg_text,
    )
    return compiled, findings


def _run_local_wasm_audit(
    svg_input: Union[str, Path],
    expect_pen: int,
    target_w_mm: Optional[float],
    target_h_mm: Optional[float],
) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Invoke qa/wasm/audit_joy_xtra.mjs via Node when available; gracefully report skip reason otherwise."""
    node_bin = shutil.which("node")
    if not node_bin:
        return None, "node_not_found"
    if not _AUDIT_MJS_PATH.is_file():
        return None, "audit_joy_xtra_mjs_not_found"

    is_inline = isinstance(svg_input, str) and svg_input.lstrip().startswith("<")
    if is_inline:
        with tempfile.TemporaryDirectory(prefix="cricut_vm_") as td:
            tmp_svg = Path(td) / "input.svg"
            tmp_svg.write_text(svg_input, encoding="utf-8")
            return _exec_wasm_subprocess(node_bin, tmp_svg, expect_pen, target_w_mm, target_h_mm), None
    return _exec_wasm_subprocess(node_bin, Path(svg_input), expect_pen, target_w_mm, target_h_mm), None


def _exec_wasm_subprocess(
    node_bin: str,
    svg_path: Path,
    expect_pen: int,
    target_w_mm: Optional[float],
    target_h_mm: Optional[float],
) -> Dict[str, Any]:
    cmd = [node_bin, str(_AUDIT_MJS_PATH), "--single", str(svg_path), str(int(expect_pen))]
    if target_w_mm is not None and target_h_mm is not None:
        cmd.extend([f"{float(target_w_mm):.3f}", f"{float(target_h_mm):.3f}"])
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"pass": False, "scale_err_mm": 999.0, "error": f"CriCanvas WASM execution failed: {exc}"}
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return {
            "pass": False,
            "scale_err_mm": 999.0,
            "error": proc.stderr.strip() or f"audit_joy_xtra.mjs exited with code {proc.returncode}",
        }
    try:
        return json.loads(lines[-1])
    except json.JSONDecodeError as exc:
        return {"pass": False, "scale_err_mm": 999.0, "error": f"Invalid WASM JSON output: {exc}"}


def _check_wasm_parity(
    compiled: _CompiledSVG,
    *,
    svg_input: Union[str, Path],
    target_w_mm: Optional[float],
    target_h_mm: Optional[float],
    expect_pen: Optional[int],
    wasm_audit_fn: Optional[WasmAuditFn],
    wasm_row: Optional[Dict[str, Any]],
    run_wasm: Optional[bool],
) -> Tuple[List[VirtualCutFinding], Dict[str, Any]]:
    """Check 1: CriCanvas.wasm native parser & mat-packing parity (or offline pure-Python scale audit)."""
    findings: List[VirtualCutFinding] = []
    metrics: Dict[str, Any] = {"wasm_verified": False}
    vm_cut_layers = len(compiled.cut_layers)
    vm_pen_layers = len(compiled.pen_layers)
    eff_expect_pen = int(expect_pen) if expect_pen is not None else vm_pen_layers

    row: Optional[Dict[str, Any]] = dict(wasm_row) if wasm_row is not None else None
    if row is None and run_wasm is not False:
        if wasm_audit_fn is not None:
            tw = float(target_w_mm) if target_w_mm is not None else float(compiled.header_w_mm)
            th = float(target_h_mm) if target_h_mm is not None else float(compiled.header_h_mm)
            if isinstance(svg_input, str) and svg_input.lstrip().startswith("<"):
                with tempfile.TemporaryDirectory(prefix="cricut_vm_") as td:
                    tmp_svg = Path(td) / "input.svg"
                    tmp_svg.write_text(svg_input, encoding="utf-8")
                    row = wasm_audit_fn(str(tmp_svg), eff_expect_pen, tw, th)
            else:
                row = wasm_audit_fn(str(svg_input), eff_expect_pen, tw, th)
        elif run_wasm is True:
            row, skip_reason = _run_local_wasm_audit(svg_input, eff_expect_pen, target_w_mm, target_h_mm)
            if skip_reason:
                metrics["wasm_skipped_reason"] = skip_reason

    vm_w_mm = 0.0
    vm_h_mm = 0.0
    if compiled.geom_bounds_mm is not None:
        gx0, gy0, gx1, gy1 = compiled.geom_bounds_mm
        vm_w_mm = gx1 - gx0
        vm_h_mm = gy1 - gy0

    if row is None:
        scale_err = compiled.header_scale_err_mm
        if target_w_mm is not None and target_h_mm is not None:
            scale_err = max(
                scale_err,
                abs(compiled.header_w_mm - float(target_w_mm)),
                abs(compiled.header_h_mm - float(target_h_mm)),
            )
        if compiled.geom_bounds_mm is not None and compiled.vb_w_mm > 0.0 and compiled.vb_h_mm > 0.0:
            gx0, gy0, gx1, gy1 = compiled.geom_bounds_mm
            over_x = max(0.0, gx1 - compiled.vb_w_mm)
            over_y = max(0.0, gy1 - compiled.vb_h_mm)
            if over_x > 0.10 or over_y > 0.10:
                scale_err = max(scale_err, over_x, over_y)
        metrics["scale_err_mm"] = round(float(scale_err), 4)
        if not compiled.has_valid_viewbox or scale_err > SCALE_ERR_MAX_MM:
            findings.append(
                VirtualCutFinding(
                    code="VM_WASM_SCALE_ERR",
                    severity="ERROR",
                    check_group="1_wasm_parity",
                    layer_id="SVG",
                    measured=round(float(scale_err), 4),
                    threshold=SCALE_ERR_MAX_MM,
                    message=f"Offline header/viewBox scale error {scale_err:.4f} mm exceeds {SCALE_ERR_MAX_MM:.2f} mm.",
                )
            )
        return findings, metrics

    metrics["wasm_verified"] = True
    metrics["wasm_pass"] = bool(row.get("pass", True))
    if "mats" in row and row["mats"] is not None:
        metrics["wasm_mats"] = int(row["mats"])
    if "scale_err_mm" in row and row["scale_err_mm"] is not None:
        metrics["scale_err_mm"] = round(float(row["scale_err_mm"]), 4)
    else:
        metrics["scale_err_mm"] = round(float(compiled.header_scale_err_mm), 4)
    if "wasm_outer_before_inner_count" in row and row["wasm_outer_before_inner_count"] is not None:
        metrics["wasm_outer_before_inner_count"] = int(row["wasm_outer_before_inner_count"])

    if "pass" in row and not bool(row["pass"]):
        findings.append(
            VirtualCutFinding(
                code="VM_WASM_FAILED",
                severity="ERROR",
                check_group="1_wasm_parity",
                layer_id="WASM",
                message=f"CriCanvas.wasm rejected SVG: {row.get('error') or row.get('layout_result') or 'pass=False'}",
            )
        )

    if row.get("scale_err_mm") is not None and float(row["scale_err_mm"]) > SCALE_ERR_MAX_MM:
        findings.append(
            VirtualCutFinding(
                code="VM_WASM_SCALE_ERR",
                severity="ERROR",
                check_group="1_wasm_parity",
                layer_id="WASM",
                measured=round(float(row["scale_err_mm"]), 4),
                threshold=SCALE_ERR_MAX_MM,
                message=f"CriCanvas.wasm scale_err_mm={float(row['scale_err_mm']):.4f} mm exceeds {SCALE_ERR_MAX_MM:.2f} mm.",
            )
        )
    elif (
        row.get("geom_w_pt") is not None
        and row.get("geom_h_pt") is not None
        and float(row["geom_w_pt"]) > 0.0
        and float(row["geom_h_pt"]) > 0.0
        and compiled.geom_bounds_mm is not None
    ):
        dw = abs(float(row["geom_w_pt"]) * MM_PER_PT - vm_w_mm)
        dh = abs(float(row["geom_h_pt"]) * MM_PER_PT - vm_h_mm)
        diff_mm = max(dw, dh)
        if diff_mm > SCALE_ERR_MAX_MM:
            findings.append(
                VirtualCutFinding(
                    code="VM_WASM_SCALE_ERR",
                    severity="ERROR",
                    check_group="1_wasm_parity",
                    layer_id="WASM",
                    measured=round(diff_mm, 4),
                    threshold=SCALE_ERR_MAX_MM,
                    message=f"VM vs CriCanvas.wasm geometry bounds differ by {diff_mm:.4f} mm.",
                )
            )

    layer_drop_reasons: List[str] = []
    if "layers" in row and row["layers"] is not None and int(row["layers"]) != vm_cut_layers:
        layer_drop_reasons.append(f"wasm_layers={int(row['layers'])} != vm_cut_layers={vm_cut_layers}")
    if int(row.get("ghost_layer_count", 0) or 0) > 0:
        layer_drop_reasons.append(f"ghost_layer_count={int(row['ghost_layer_count'])}")
    if "mat_items" in row and row["mat_items"] is not None and int(row["mat_items"]) != (vm_cut_layers + vm_pen_layers):
        layer_drop_reasons.append(f"mat_items={int(row['mat_items'])} != expected={vm_cut_layers + vm_pen_layers}")
    if layer_drop_reasons:
        findings.append(
            VirtualCutFinding(
                code="VM_WASM_LAYER_DROPPED",
                severity="ERROR",
                check_group="1_wasm_parity",
                layer_id="WASM",
                message="CriCanvas.wasm layer parity mismatch: " + "; ".join(layer_drop_reasons),
            )
        )

    pen_issues: List[str] = []
    if "pen" in row and row["pen"] is not None:
        w_pen = int(row["pen"])
        if w_pen != vm_pen_layers:
            pen_issues.append(f"wasm_pen={w_pen} != vm_pen_layers={vm_pen_layers}")
        if expect_pen is not None and w_pen < int(expect_pen):
            pen_issues.append(f"wasm_pen={w_pen} < expect_pen={int(expect_pen)}")
        if "pen_attached_on_mat" in row and row["pen_attached_on_mat"] is not None:
            if int(row["pen_attached_on_mat"]) != w_pen:
                pen_issues.append(f"pen_attached_on_mat={int(row['pen_attached_on_mat'])} != pen={w_pen}")
    if int(row.get("malformed_pen", 0) or 0) > 0:
        pen_issues.append(f"malformed_pen={int(row['malformed_pen'])}")
    raw_val_errs = row.get("native_validation_errors")
    if isinstance(raw_val_errs, list) and len(raw_val_errs) > 0:
        pen_issues.append(f"native_validation_errors={raw_val_errs[:3]}")
    elif isinstance(raw_val_errs, (int, float)) and raw_val_errs > 0:
        pen_issues.append(f"native_validation_errors={int(raw_val_errs)}")
    if pen_issues:
        findings.append(
            VirtualCutFinding(
                code="VM_WASM_PEN_MISMATCH",
                severity="ERROR",
                check_group="1_wasm_parity",
                layer_id="WASM",
                message="CriCanvas.wasm pen/tool contract failure: " + "; ".join(pen_issues),
            )
        )

    max_mat_w_pt = row.get("max_mat_w_pt")
    max_mat_h_pt = row.get("max_mat_h_pt")
    if max_mat_w_pt is not None:
        mw_mm = float(max_mat_w_pt) * MM_PER_PT
        headroom_w = JOY_XTRA_HARD_W_MM - mw_mm
        metrics["mat_headroom_w_mm"] = round(headroom_w, 3)
        if headroom_w < JOY_XTRA_MAT_HEADROOM_WARN_MM:
            findings.append(
                VirtualCutFinding(
                    code="VM_WASM_MAT_HEADROOM_TIGHT",
                    severity="WARN",
                    check_group="1_wasm_parity",
                    layer_id="WASM",
                    measured=round(headroom_w, 3),
                    threshold=JOY_XTRA_MAT_HEADROOM_WARN_MM,
                    message=(
                        f"Packed mat width {float(max_mat_w_pt):.1f} pt ({mw_mm:.2f} mm) leaves only "
                        f"{headroom_w:.3f} mm roller headroom (< {JOY_XTRA_MAT_HEADROOM_WARN_MM:.2f} mm)."
                    ),
                )
            )
    if max_mat_h_pt is not None:
        mh_mm = float(max_mat_h_pt) * MM_PER_PT
        headroom_h = JOY_XTRA_HARD_H_MM - mh_mm
        metrics["mat_headroom_h_mm"] = round(headroom_h, 3)
        if headroom_h < JOY_XTRA_MAT_HEADROOM_WARN_MM:
            findings.append(
                VirtualCutFinding(
                    code="VM_WASM_MAT_HEADROOM_TIGHT",
                    severity="WARN",
                    check_group="1_wasm_parity",
                    layer_id="WASM",
                    measured=round(headroom_h, 3),
                    threshold=JOY_XTRA_MAT_HEADROOM_WARN_MM,
                    message=(
                        f"Packed mat height {float(max_mat_h_pt):.1f} pt ({mh_mm:.2f} mm) leaves only "
                        f"{headroom_h:.3f} mm headroom (< {JOY_XTRA_MAT_HEADROOM_WARN_MM:.2f} mm)."
                    ),
                )
            )

    return findings, metrics


def _build_arc_table(
    prims: List[_PrimitiveMM],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[int]]:
    """Build dense arc-length-parameterized sample arrays and primitive-start sample indices."""
    xs_list: List[float] = []
    ys_list: List[float] = []
    vertex_sample_idxs: List[int] = []

    for prim in prims:
        vertex_sample_idxs.append(0 if not xs_list else len(xs_list) - 1)
        if prim.kind == "LINE":
            if not xs_list:
                xs_list.append(prim.coords[0])
                ys_list.append(prim.coords[1])
            xs_list.append(prim.coords[2])
            ys_list.append(prim.coords[3])
        else:
            n_st = max(4, min(128, int(math.ceil(prim.length_mm / 0.05))))
            cxs, cys, _, _, _, _ = _eval_cubic_samples(prim.coords, n_st)
            if not xs_list:
                xs_list.append(float(cxs[0]))
                ys_list.append(float(cys[0]))
            xs_list.extend(float(v) for v in cxs[1:])
            ys_list.extend(float(v) for v in cys[1:])

    if not xs_list:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty, empty, []

    xs = np.asarray(xs_list, dtype=np.float64)
    ys = np.asarray(ys_list, dtype=np.float64)
    ds = np.hypot(np.diff(xs), np.diff(ys))
    cum_s = np.concatenate(([0.0], np.cumsum(ds)))
    return xs, ys, cum_s, vertex_sample_idxs


def _point_at_arc(
    xs: np.ndarray,
    ys: np.ndarray,
    cum_s: np.ndarray,
    s_query: float,
    closed: bool,
) -> Optional[Tuple[float, float]]:
    total = float(cum_s[-1]) if len(cum_s) > 0 else 0.0
    if total <= 1e-9:
        return None
    if closed:
        sq = s_query % total
    else:
        if s_query < 0.0 or s_query > total:
            return None
        sq = s_query
    idx = int(np.searchsorted(cum_s, sq, side="right")) - 1
    idx = max(0, min(len(cum_s) - 2, idx))
    seg = float(cum_s[idx + 1] - cum_s[idx])
    t = 0.0 if seg <= 1e-12 else (sq - float(cum_s[idx])) / seg
    return (
        float(xs[idx] + t * (xs[idx + 1] - xs[idx])),
        float(ys[idx] + t * (ys[idx + 1] - ys[idx])),
    )


def _lever_chord_angle_deg(
    xs: np.ndarray,
    ys: np.ndarray,
    cum_s: np.ndarray,
    s_center: float,
    vx: float,
    vy: float,
    closed: bool,
    lever_mm: float = VM_BLADE_OFFSET_MM,
) -> Optional[float]:
    """Compute interior chord angle between curve points at s - lever_mm and s + lever_mm."""
    total = float(cum_s[-1]) if len(cum_s) > 0 else 0.0
    if total < 4.0 * lever_mm:
        return None
    p_back = _point_at_arc(xs, ys, cum_s, s_center - lever_mm, closed)
    p_fwd = _point_at_arc(xs, ys, cum_s, s_center + lever_mm, closed)
    if p_back is None or p_fwd is None:
        return None
    bvx, bvy = p_back[0] - vx, p_back[1] - vy
    fvx, fvy = p_fwd[0] - vx, p_fwd[1] - vy
    mb, mf = math.hypot(bvx, bvy), math.hypot(fvx, fvy)
    if mb < 1e-6 or mf < 1e-6:
        return None
    dot = max(-1.0, min(1.0, (bvx * fvx + bvy * fvy) / (mb * mf)))
    return math.degrees(math.acos(dot))


def _check_blade_kinematics(compiled: _CompiledSVG) -> Tuple[List[VirtualCutFinding], Dict[str, Any]]:
    """Check 2: 45-degree trailing swivel drag-blade ODE, acute corners, tight loops, micro-stabs, and seams."""
    findings: List[VirtualCutFinding] = []
    max_swivel_lag_deg = 0.0
    min_corner_deg = 180.0
    seam_sharp_count = 0
    acute_fail_count = 0
    acute_warn_count = 0
    tight_loop_count = 0
    micro_stab_count = 0
    open_subpath_count = 0
    zero_len_count = 0

    for cl in compiled.cut_layers:
        layer_plunges: List[Tuple[float, float]] = []
        for sp in cl.subpaths:
            if not sp.primitives:
                continue

            # 2a. Zero-length explicit segments & micro cut primitives
            valid_prims: List[_PrimitiveMM] = []
            for prim in sp.primitives:
                if prim.length_mm < _ZERO_SEG_LEN_MM:
                    if prim.explicit:
                        zero_len_count += 1
                        findings.append(
                            VirtualCutFinding(
                                code="VM_ZERO_LENGTH_SEG",
                                severity="ERROR",
                                check_group="2_blade_kinematics",
                                layer_id=cl.layer_id,
                                x_mm=round(prim.coords[0], 3),
                                y_mm=round(prim.coords[1], 3),
                                measured=round(prim.length_mm, 6),
                                threshold=_ZERO_SEG_LEN_MM,
                                message="Zero-length cut primitive creates redundant drag-blade dwell/stab.",
                            )
                        )
                    continue
                valid_prims.append(prim)
                if prim.length_mm < VM_MICRO_STAB_MM:
                    micro_stab_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_MICRO_STAB",
                            severity="ERROR",
                            check_group="2_blade_kinematics",
                            layer_id=cl.layer_id,
                            x_mm=round(prim.coords[0], 3),
                            y_mm=round(prim.coords[1], 3),
                            measured=round(prim.length_mm, 4),
                            threshold=VM_MICRO_STAB_MM,
                            message=(
                                f"Cut primitive length {prim.length_mm:.3f} mm is below "
                                f"{VM_MICRO_STAB_MM:.2f} mm micro-stab floor."
                            ),
                        )
                    )

            if not valid_prims:
                continue

            # 2b. Consecutive / same-layer plunge proximity (micro-stab)
            px, py = sp.start_mm
            for prev_x, prev_y in layer_plunges:
                p_dist = math.hypot(px - prev_x, py - prev_y)
                if p_dist < VM_MICRO_STAB_MM:
                    micro_stab_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_MICRO_STAB",
                            severity="ERROR",
                            check_group="2_blade_kinematics",
                            layer_id=cl.layer_id,
                            x_mm=round(px, 3),
                            y_mm=round(py, 3),
                            measured=round(p_dist, 4),
                            threshold=VM_MICRO_STAB_MM,
                            message=(
                                f"Blade plunge at ({px:.2f}, {py:.2f}) mm is only {p_dist:.3f} mm from "
                                f"another plunge (< {VM_MICRO_STAB_MM:.2f} mm)."
                            ),
                        )
                    )
                    break
            layer_plunges.append((px, py))

            # 2c. Open cut subpath check
            end_gap = math.hypot(sp.end_mm[0] - sp.start_mm[0], sp.end_mm[1] - sp.start_mm[1])
            eff_closed = sp.closed or (end_gap <= _OPEN_SUBPATH_TOL_MM)
            if not eff_closed:
                open_subpath_count += 1
                findings.append(
                    VirtualCutFinding(
                        code="VM_OPEN_CUT_SUBPATH",
                        severity="ERROR",
                        check_group="2_blade_kinematics",
                        layer_id=cl.layer_id,
                        x_mm=round(sp.end_mm[0], 3),
                        y_mm=round(sp.end_mm[1], 3),
                        measured=round(end_gap, 3),
                        threshold=_OPEN_SUBPATH_TOL_MM,
                        message=(
                            f"Open cut contour leaves {end_gap:.2f} mm unclosed gap from plunge origin "
                            f"({sp.start_mm[0]:.2f}, {sp.start_mm[1]:.2f}) mm."
                        ),
                    )
                )

            xs, ys, cum_s, v_idxs = _build_arc_table(valid_prims)
            n_prims = len(valid_prims)

            # 2d. Analytical + 0.25 mm lever-arm acute corner audit & corner seam check
            acute_candidates: List[Tuple[float, float, float]] = []
            for k in range(n_prims):
                if k == 0 and not eff_closed:
                    continue
                p_prev = valid_prims[(k - 1) % n_prims]
                p_next = valid_prims[k]
                t_in = _prim_end_tangent(p_prev)
                t_out = _prim_start_tangent(p_next)
                if t_in is None or t_out is None:
                    continue
                vx, vy = p_next.coords[0], p_next.coords[1]
                ana_deg = _interior_corner_deg(t_in, t_out)
                s_here = float(cum_s[v_idxs[k]]) if k < len(v_idxs) else 0.0
                chord_deg = _lever_chord_angle_deg(xs, ys, cum_s, s_here, vx, vy, eff_closed)
                eff_deg = min(ana_deg, chord_deg) if chord_deg is not None else ana_deg
                if eff_deg < min_corner_deg:
                    min_corner_deg = eff_deg

                if k == 0 and eff_closed and eff_deg < (VM_SEAM_CORNER_WARN_DEG - 1e-3):
                    seam_sharp_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_SEAM_ON_SHARP_CORNER",
                            severity="WARN",
                            check_group="2_blade_kinematics",
                            layer_id=cl.layer_id,
                            x_mm=round(vx, 3),
                            y_mm=round(vy, 3),
                            measured=round(eff_deg, 2),
                            threshold=VM_SEAM_CORNER_WARN_DEG,
                            message=(
                                f"Blade plunge/closure seam sits on a {eff_deg:.1f}° corner "
                                f"(< {VM_SEAM_CORNER_WARN_DEG:.0f}°); relocate seam to mid-edge."
                            ),
                        )
                    )

                if eff_deg < VM_SWIVEL_ACUTE_WARN_DEG:
                    acute_candidates.append((eff_deg, vx, vy))

            # Scan interior cubic samples for sub-millimeter cubic kinks missed at endpoints
            if len(cum_s) > 4 and float(cum_s[-1]) >= 4.0 * VM_BLADE_OFFSET_MM:
                for p_i, prim in enumerate(valid_prims):
                    if prim.kind != "CUBIC":
                        continue
                    s_idx = v_idxs[p_i]
                    e_idx = v_idxs[p_i + 1] if (p_i + 1) < len(v_idxs) else len(xs) - 1
                    for j in range(s_idx + 1, e_idx):
                        c_deg = _lever_chord_angle_deg(
                            xs, ys, cum_s, float(cum_s[j]), float(xs[j]), float(ys[j]), eff_closed
                        )
                        if c_deg is not None and c_deg < VM_SWIVEL_ACUTE_WARN_DEG:
                            if c_deg < min_corner_deg:
                                min_corner_deg = c_deg
                            acute_candidates.append((c_deg, float(xs[j]), float(ys[j])))

            # Deduplicate acute corners within 0.50 mm keeping the sharpest angle per corner
            acute_candidates.sort(key=lambda item: item[0])
            emitted_acute: List[Tuple[float, float]] = []
            for deg, ax, ay in acute_candidates:
                if any(math.hypot(ax - ex, ay - ey) < 0.50 for ex, ey in emitted_acute):
                    continue
                emitted_acute.append((ax, ay))
                if deg < VM_SWIVEL_ACUTE_FAIL_DEG:
                    acute_fail_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_SWIVEL_ACUTE_FAIL",
                            severity="ERROR",
                            check_group="2_blade_kinematics",
                            layer_id=cl.layer_id,
                            x_mm=round(ax, 3),
                            y_mm=round(ay, 3),
                            measured=round(deg, 2),
                            threshold=VM_SWIVEL_ACUTE_FAIL_DEG,
                            message=(
                                f"Acute {deg:.1f}° corner exceeds 45° drag-blade swivel tear limit "
                                f"(< {VM_SWIVEL_ACUTE_FAIL_DEG:.1f}°)."
                            ),
                        )
                    )
                else:
                    acute_warn_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_SWIVEL_ACUTE_WARN",
                            severity="WARN",
                            check_group="2_blade_kinematics",
                            layer_id=cl.layer_id,
                            x_mm=round(ax, 3),
                            y_mm=round(ay, 3),
                            measured=round(deg, 2),
                            threshold=VM_SWIVEL_ACUTE_WARN_DEG,
                            message=(
                                f"Sharp {deg:.1f}° corner enters swivel-torque warning band "
                                f"({VM_SWIVEL_ACUTE_FAIL_DEG:.0f}°..{VM_SWIVEL_ACUTE_WARN_DEG:.0f}°)."
                            ),
                        )
                    )

            # 2e. 45-degree trailing swivel-blade ODE + sustained tight drag loop curvature sweep
            tight_loop_flagged = False
            first_t = _prim_start_tangent(valid_prims[0])
            theta = math.atan2(first_t[1], first_t[0]) if first_t is not None else 0.0
            cur_tight_sweep_deg = 0.0
            tight_pts: List[Tuple[float, float]] = []
            first_span_tight_sweep_deg = 0.0
            in_initial_tight_span = True
            first_span_pts: List[Tuple[float, float]] = []
            max_track_err = 0.0
            max_track_pt = sp.start_mm

            def _record_tight_loop(cx_l: float, cy_l: float, meas_r: float, reason: str) -> None:
                nonlocal tight_loop_flagged, tight_loop_count
                if tight_loop_flagged:
                    return
                tight_loop_flagged = True
                tight_loop_count += 1
                findings.append(
                    VirtualCutFinding(
                        code="VM_DRAG_LOOP_TIGHT",
                        severity="ERROR",
                        check_group="2_blade_kinematics",
                        layer_id=cl.layer_id,
                        x_mm=round(cx_l, 3),
                        y_mm=round(cy_l, 3),
                        measured=round(meas_r, 3),
                        threshold=VM_DRAG_LOOP_MIN_RADIUS_MM,
                        message=reason,
                    )
                )

            cur_arc_s = 0.0
            s_since_corner = 0.0
            for k, prim in enumerate(valid_prims):
                # Reset continuous curvature sweep and corner-settlement window across sharp C0 corners
                if k > 0:
                    t_prev_end = _prim_end_tangent(valid_prims[k - 1])
                    t_cur_start = _prim_start_tangent(prim)
                    if t_prev_end is not None and t_cur_start is not None:
                        if _interior_corner_deg(t_prev_end, t_cur_start) < 150.0:
                            cur_tight_sweep_deg = 0.0
                            tight_pts = []
                            in_initial_tight_span = False
                            s_since_corner = 0.0

                if prim.kind == "LINE":
                    cur_tight_sweep_deg = 0.0
                    tight_pts = []
                    in_initial_tight_span = False
                    dx = prim.coords[2] - prim.coords[0]
                    dy = prim.coords[3] - prim.coords[1]
                    phi = math.atan2(dy, dx)
                    psi0 = _wrap_angle(phi - theta)
                    lag_deg = abs(math.degrees(psi0))
                    if lag_deg > max_swivel_lag_deg:
                        max_swivel_lag_deg = lag_deg
                    # Exact closed-form ODE solution for constant heading along LINE
                    if abs(abs(psi0) - math.pi) < 1e-6:
                        theta = phi
                    else:
                        half_tan = math.tan(0.5 * psi0) * math.exp(-prim.length_mm / VM_BLADE_OFFSET_MM)
                        psi_end = 2.0 * math.atan(half_tan)
                        theta = _wrap_angle(phi - psi_end)
                    cur_arc_s += prim.length_mm
                    s_since_corner += prim.length_mm
                else:
                    n_st = max(4, min(160, int(math.ceil(prim.length_mm / 0.05))))
                    cxs, cys, cdx, cdy, cddx, cddy = _eval_cubic_samples(prim.coords, n_st)
                    seg_dx = np.diff(cxs)
                    seg_dy = np.diff(cys)
                    seg_ds = np.hypot(seg_dx, seg_dy)
                    seg_phi = np.arctan2(seg_dy, seg_dx)
                    # Analytical curvature at segment midpoints via sample averages
                    sp2 = cdx * cdx + cdy * cdy
                    sp32 = np.power(np.maximum(sp2, 1e-12), 1.5)
                    kappa = np.abs(cdx * cddy - cdy * cddx) / sp32
                    mid_kappa = 0.5 * (kappa[:-1] + kappa[1:])
                    for j in range(len(seg_ds)):
                        ds_j = float(seg_ds[j])
                        if ds_j <= 1e-9:
                            continue
                        phi_j = float(seg_phi[j])
                        psi_j = _wrap_angle(phi_j - theta)
                        lag_deg = abs(math.degrees(psi_j))
                        if lag_deg > max_swivel_lag_deg:
                            max_swivel_lag_deg = lag_deg
                        # Exact closed-form ODE step on constant-heading chord ds_j (unconditionally stable for any ds_j > 0)
                        if abs(abs(psi_j) - math.pi) < 1e-6:
                            theta = phi_j
                        else:
                            half_tan = math.tan(0.5 * psi_j) * math.exp(-ds_j / VM_BLADE_OFFSET_MM)
                            psi_end = 2.0 * math.atan(half_tan)
                            theta = _wrap_angle(phi_j - psi_end)
                        cur_arc_s += ds_j
                        s_since_corner += ds_j

                        # Blade tip tracking deviation during settled smooth-curve motion (away from C0 corners)
                        if s_since_corner >= 2.0 * VM_BLADE_OFFSET_MM:
                            tip_x = float(cxs[j + 1]) - VM_BLADE_OFFSET_MM * math.cos(theta)
                            tip_y = float(cys[j + 1]) - VM_BLADE_OFFSET_MM * math.sin(theta)
                            ref_pt = _point_at_arc(xs, ys, cum_s, cur_arc_s - VM_BLADE_OFFSET_MM, eff_closed)
                            if ref_pt is not None:
                                t_err = math.hypot(tip_x - ref_pt[0], tip_y - ref_pt[1])
                                if t_err > max_track_err:
                                    max_track_err = t_err
                                    max_track_pt = (float(cxs[j + 1]), float(cys[j + 1]))

                        kap_j = float(mid_kappa[j])
                        r_j = (1.0 / kap_j) if kap_j > 1e-9 else 1e9
                        if r_j < VM_DRAG_LOOP_MIN_RADIUS_MM:
                            sweep_inc = math.degrees(kap_j * ds_j)
                            cur_tight_sweep_deg += sweep_inc
                            pt_m = (float(cxs[j + 1]), float(cys[j + 1]))
                            tight_pts.append(pt_m)
                            if in_initial_tight_span:
                                first_span_tight_sweep_deg += sweep_inc
                                first_span_pts.append(pt_m)
                            if cur_tight_sweep_deg >= VM_DRAG_LOOP_MIN_SWEEP_DEG and not tight_loop_flagged:
                                cx_m = float(np.mean([p[0] for p in tight_pts]))
                                cy_m = float(np.mean([p[1] for p in tight_pts]))
                                _record_tight_loop(
                                    cx_m,
                                    cy_m,
                                    r_j,
                                    f"Sustained tight drag-blade curvature R={r_j:.2f} mm over "
                                    f"{cur_tight_sweep_deg:.0f}° (< {VM_DRAG_LOOP_MIN_RADIUS_MM:.2f} mm).",
                                )
                        else:
                            cur_tight_sweep_deg = 0.0
                            tight_pts = []
                            in_initial_tight_span = False

            # Handle wrap-around smooth tight curvature spanning across vertex 0 of a closed contour
            if (
                not tight_loop_flagged
                and eff_closed
                and not in_initial_tight_span
                and cur_tight_sweep_deg > 0.0
                and first_span_tight_sweep_deg > 0.0
            ):
                t_last = _prim_end_tangent(valid_prims[-1])
                t_first = _prim_start_tangent(valid_prims[0])
                if t_last is not None and t_first is not None and _interior_corner_deg(t_last, t_first) >= 150.0:
                    comb_sweep = cur_tight_sweep_deg + first_span_tight_sweep_deg
                    if comb_sweep >= VM_DRAG_LOOP_MIN_SWEEP_DEG:
                        all_pts = tight_pts + first_span_pts
                        cx_m = float(np.mean([p[0] for p in all_pts]))
                        cy_m = float(np.mean([p[1] for p in all_pts]))
                        _record_tight_loop(
                            cx_m,
                            cy_m,
                            VM_DRAG_LOOP_MIN_RADIUS_MM * 0.8,
                            f"Sustained tight drag-blade loop spanning {comb_sweep:.0f}° "
                            f"(R < {VM_DRAG_LOOP_MIN_RADIUS_MM:.2f} mm).",
                        )

            # Compact closed curved loop or severe swivel tracking error (> 0.35 mm)
            if not tight_loop_flagged and eff_closed and any(p.kind == "CUBIC" for p in valid_prims):
                ring_pts = _sample_subpath_polyline_mm(sp, cubic_step_mm=0.10)
                if len(ring_pts) >= 4:
                    try:
                        rp = Polygon(ring_pts)
                        if not rp.is_valid:
                            rp = rp.buffer(0)
                        if not rp.is_empty and rp.geom_type == "Polygon":
                            perim = float(rp.length)
                            circ = (4.0 * math.pi * float(rp.area)) / (perim * perim) if perim > 1e-6 else 0.0
                            if circ >= 0.45 and rp.buffer(-VM_DRAG_LOOP_MIN_RADIUS_MM).is_empty:
                                c = rp.centroid
                                est_r = 0.5 * _inscribed_width_mm(rp, VM_DRAG_LOOP_MIN_RADIUS_MM)
                                _record_tight_loop(
                                    float(c.x),
                                    float(c.y),
                                    est_r,
                                    f"Closed curved loop inscribed radius {est_r:.2f} mm < "
                                    f"{VM_DRAG_LOOP_MIN_RADIUS_MM:.2f} mm drag-blade swivel limit.",
                                )
                    except Exception:
                        pass

            if not tight_loop_flagged and max_track_err > VM_DRAG_LOOP_MIN_RADIUS_MM:
                _record_tight_loop(
                    max_track_pt[0],
                    max_track_pt[1],
                    max_track_err,
                    f"Swivel blade tracking error {max_track_err:.2f} mm exceeds {VM_DRAG_LOOP_MIN_RADIUS_MM:.2f} mm.",
                )

    metrics = {
        "max_swivel_torque_deg": round(max_swivel_lag_deg, 2),
        "min_corner_angle_deg": round(min_corner_deg, 2),
        "seam_sharp_corner_count": seam_sharp_count,
        "acute_fail_count": acute_fail_count,
        "acute_warn_count": acute_warn_count,
        "tight_loop_count": tight_loop_count,
        "micro_stab_count": micro_stab_count,
        "open_subpath_count": open_subpath_count,
        "zero_len_seg_count": zero_len_count,
    }
    return findings, metrics


@dataclass
class _RingRecord:
    subpath: _SubpathMM
    poly: Polygon
    signed_area: float
    depth: int = 0
    parent_idx: Optional[int] = None


def _shoelace_signed_area(pts: Sequence[Tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    arr = np.asarray(pts, dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _build_layer_rings(cl: _CompiledLayer) -> List[_RingRecord]:
    """Build valid millimeter polygons, shoelace signed areas, nesting depths, and immediate parent links."""
    rings: List[_RingRecord] = []
    for sp in cl.subpaths:
        if not sp.primitives:
            continue
        end_gap = math.hypot(sp.end_mm[0] - sp.start_mm[0], sp.end_mm[1] - sp.start_mm[1])
        if not (sp.closed or end_gap <= _OPEN_SUBPATH_TOL_MM):
            continue
        pts = _sample_subpath_polyline_mm(sp, cubic_step_mm=0.20)
        if len(pts) < 3:
            continue
        s_area = _shoelace_signed_area(pts)
        if abs(s_area) < 1e-6:
            continue
        try:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            polys = _iter_polygons(poly)
            if not polys:
                continue
            main_p = max(polys, key=lambda g: g.area)
            if main_p.area < 1e-6:
                continue
            rings.append(_RingRecord(subpath=sp, poly=main_p, signed_area=s_area))
        except Exception:
            continue

    n_r = len(rings)
    if n_r <= 1:
        return rings

    geoms = [r.poly for r in rings]
    rep_pts = [r.poly.representative_point() for r in rings]
    tree = STRtree(geoms)
    for j in range(n_r):
        cand_idxs = tree.query(rep_pts[j])
        enclosing: List[int] = []
        aj = rings[j].poly.area
        for i in cand_idxs:
            ii = int(i)
            if ii == j:
                continue
            if rings[ii].poly.area <= aj * 1.001:
                continue
            if rings[ii].poly.contains(rep_pts[j]):
                enclosing.append(ii)
        rings[j].depth = len(enclosing)
        if enclosing:
            rings[j].parent_idx = min(enclosing, key=lambda idx: rings[idx].poly.area)
    return rings


def _inscribed_width_mm(poly: Polygon, hi_r: float) -> float:
    """Estimate 2 * max inscribed radius of a polygon via binary search on buffer(-r) in [0, hi_r]."""
    lo = 0.0
    hi = float(hi_r)
    for _ in range(10):
        mid = 0.5 * (lo + hi)
        if poly.buffer(-mid, quad_segs=4).is_empty:
            hi = mid
        else:
            lo = mid
    return 2.0 * lo


def _chunk_subpaths_for_proximity(
    cl: _CompiledLayer,
    max_chunk_mm: float = 2.0,
) -> List[Tuple[int, float, float, float, bool, LineString]]:
    """Split layer cut subpaths into <= max_chunk_mm LineString chunks with arc-length intervals."""
    chunks: List[Tuple[int, float, float, float, bool, LineString]] = []
    for sp in cl.subpaths:
        pts = _sample_subpath_polyline_mm(sp, cubic_step_mm=0.20)
        if len(pts) < 2:
            continue
        end_gap = math.hypot(sp.end_mm[0] - sp.start_mm[0], sp.end_mm[1] - sp.start_mm[1])
        eff_closed = sp.closed or (end_gap <= _OPEN_SUBPATH_TOL_MM)
        if eff_closed and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) > 1e-6:
            pts.append(pts[0])

        # Subdivide any long straight segment so no chunk exceeds max_chunk_mm
        dense: List[Tuple[float, float]] = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            d = math.hypot(b[0] - a[0], b[1] - a[1])
            if d <= 1e-7:
                continue
            if d > max_chunk_mm:
                n_div = int(math.ceil(d / max_chunk_mm))
                for step in range(1, n_div + 1):
                    t = step / float(n_div)
                    dense.append((a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])))
            else:
                dense.append(b)
        if len(dense) < 2:
            continue

        arr = np.asarray(dense, dtype=np.float64)
        seg_lens = np.hypot(np.diff(arr[:, 0]), np.diff(arr[:, 1]))
        total_len = float(np.sum(seg_lens))
        if total_len <= 1e-6:
            continue

        cur_pts: List[Tuple[float, float]] = [dense[0]]
        cur_start = 0.0
        cur_acc = 0.0
        arc_pos = 0.0
        for idx_s, sl in enumerate(seg_lens):
            sl_f = float(sl)
            if cur_acc + sl_f > max_chunk_mm and len(cur_pts) >= 2:
                chunks.append((sp.subpath_idx, cur_start, arc_pos, total_len, eff_closed, LineString(cur_pts)))
                cur_pts = [dense[idx_s], dense[idx_s + 1]]
                cur_start = arc_pos
                cur_acc = sl_f
            else:
                cur_pts.append(dense[idx_s + 1])
                cur_acc += sl_f
            arc_pos += sl_f
        if len(cur_pts) >= 2:
            chunks.append((sp.subpath_idx, cur_start, arc_pos, total_len, eff_closed, LineString(cur_pts)))
    return chunks


def _interval_arc_gap(s1: float, e1: float, s2: float, e2: float, total: float, closed: bool) -> float:
    """Return shortest arc-length gap between [s1, e1] and [s2, e2] along an open or closed curve."""
    if not (e1 < s2 or e2 < s1):
        return 0.0
    direct = (s2 - e1) if e1 <= s2 else (s1 - e2)
    if not closed:
        return direct
    wrap = (s1 + total - e2) if e1 <= s2 else (s2 + total - e1)
    return min(direct, max(0.0, wrap))


def _resolve_allow_multipiece_layers(
    compiled: _CompiledSVG,
    svg_input: Union[str, Path],
    allow_multipiece_layers: Optional[Sequence[int]],
    pinned_tail: int,
) -> Set[int]:
    """Resolve allowed multi-piece layer indices: explicit list verbatim, or auto-detect from sibling manifest / layer IDs."""
    if allow_multipiece_layers is not None:
        return {int(i) for i in allow_multipiece_layers}

    # Auto mode (allow_multipiece_layers is None):
    # 1) Prefer sibling manifest.json beside svg_path when present.
    if not (isinstance(svg_input, str) and svg_input.lstrip().startswith("<")):
        manifest_path = Path(svg_input).parent / "manifest.json"
        if manifest_path.is_file():
            try:
                data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                data = None
            if isinstance(data, dict):
                mp_set: Set[int] = set()
                for item in (data.get("multipiece_layers") or ()):
                    if isinstance(item, dict) and item.get("layer_idx") is not None:
                        mp_set.add(int(item["layer_idx"]))
                    elif isinstance(item, int) and not isinstance(item, bool):
                        mp_set.add(int(item))
                for sw in (data.get("swatches") or ()):
                    if not isinstance(sw, dict) or sw.get("layer_idx") is None:
                        continue
                    if sw.get("is_multipiece_applique") or sw.get("is_text_banner"):
                        mp_set.add(int(sw["layer_idx"]))
                for key in ("is_multipiece_applique", "is_text_banner"):
                    val = data.get(key)
                    if isinstance(val, (list, tuple)):
                        for idx in val:
                            if isinstance(idx, int) and not isinstance(idx, bool):
                                mp_set.add(int(idx))
                spec = data.get("spec") if isinstance(data.get("spec"), dict) else {}
                mode = str(spec.get("mode") or "").strip().lower()
                has_text = bool(str(spec.get("custom_text") or "").strip())
                if (
                    int(pinned_tail) <= 0
                    and mode in ("diecut_cake_topper", "diecut_ornament")
                    and has_text
                    and compiled.cut_layers
                ):
                    mp_set.add(len(compiled.cut_layers) - 1)
                return mp_set

    # 2) Standalone SVG (no sibling manifest.json): detect explicit _FlatGlue_ / _Text_ / _Letters_ tags
    #    ONLY when the layer does not carry a single-piece Foam/Base/Frame/LED tag.
    mp_auto: Set[int] = set()
    for cl in compiled.cut_layers:
        lid = cl.layer_id or ""
        if _AUTO_MP_TAG_RE.search(lid) and not _AUTO_SINGLE_TAG_RE.search(lid):
            mp_auto.add(int(cl.layer_idx))
    return mp_auto


def _select_vm_text_layer(
    compiled: _CompiledSVG,
    rings_by_layer: Dict[int, List[_RingRecord]],
    explicit_text_set: Set[int],
) -> Optional[_CompiledLayer]:
    """Locate the banner/greeting letter layer for VM typography verification."""
    if not compiled.cut_layers:
        return None
    if explicit_text_set:
        for cl in reversed(compiled.cut_layers):
            if cl.layer_idx in explicit_text_set:
                return cl

    w_mm = max(compiled.header_w_mm, compiled.vb_w_mm, 1.0)
    h_mm = max(compiled.header_h_mm, compiled.vb_h_mm, 1.0)
    canvas_area = w_mm * h_mm

    def _outers_and_holes(lidx: int) -> Tuple[List[Polygon], List[Polygon]]:
        rs = rings_by_layer.get(lidx, [])
        outers = [r.poly for r in rs if r.depth % 2 == 0 and float(r.poly.area) >= 0.45]
        holes = [r.poly for r in rs if r.depth % 2 == 1 and float(r.poly.area) >= 0.45]
        return outers, holes

    # Exclude contiguous outer MatFrame bevel layers at the top of the stack
    frame_idxs: Set[int] = set()
    for cl in reversed(compiled.cut_layers):
        outers, holes = _outers_and_holes(cl.layer_idx)
        if len(outers) == 1 and holes:
            x0, y0, x1, y1 = outers[0].bounds
            max_h = max((float(hp.area) for hp in holes), default=0.0)
            if (x1 - x0) >= 0.92 * w_mm and (y1 - y0) >= 0.92 * h_mm and max_h >= 0.20 * canvas_area:
                frame_idxs.add(cl.layer_idx)
                continue
        break

    non_frame = [cl for cl in compiled.cut_layers if cl.layer_idx not in frame_idxs]
    if not non_frame:
        return compiled.cut_layers[-1]

    for cl in reversed(non_frame):
        outers, _ = _outers_and_holes(cl.layer_idx)
        if _EXPLICIT_TEXT_ID_RE.search(cl.layer_id or "") and outers:
            return cl

    for pos in range(len(non_frame) - 1, 0, -1):
        cl = non_frame[pos]
        prev_cl = non_frame[pos - 1]
        outers, holes = _outers_and_holes(cl.layer_idx)
        prev_outers, prev_holes = _outers_and_holes(prev_cl.layer_idx)
        d0_outers = [r.poly for r in rings_by_layer.get(cl.layer_idx, []) if r.depth == 0 and float(r.poly.area) >= 0.45]
        # 1. Single-piece inverted stencil-window plaque seated atop solid dark backing
        if (
            len(d0_outers) == 1
            and len(holes) >= 2
            and len(prev_outers) == 1
            and not prev_holes
            and float(prev_outers[0].area) < 0.45 * canvas_area
            and float(d0_outers[0].area) < 0.45 * canvas_area
        ):
            px0, py0, px1, py1 = prev_outers[0].bounds
            tx0, ty0, tx1, ty1 = d0_outers[0].bounds
            pbw, pbh = float(px1 - px0), float(py1 - py0)
            if (
                (px0 - 2.5) <= tx0 and tx1 <= (px1 + 2.5)
                and (py0 - 2.5) <= ty0 and ty1 <= (py1 + 2.5)
                and pbh > 1e-3 and (pbw / pbh) >= 1.8
                and float(prev_outers[0].area) / max(1e-3, pbw * pbh) >= 0.72
            ):
                return cl
        # 2. Legacy loose-letter banner seated atop solid plaque
        if not _is_text_layer_id(cl.layer_id):
            continue
        if len(outers) >= 2 and len(prev_outers) == 1 and float(prev_outers[0].area) < 0.45 * canvas_area:
            px0, py0, px1, py1 = prev_outers[0].bounds
            inside = sum(
                1 for p in outers
                if (px0 - 1.0) <= float(p.centroid.x) <= (px1 + 1.0)
                and (py0 - 1.0) <= float(p.centroid.y) <= (py1 + 1.0)
            )
            if inside / float(len(outers)) >= 0.80:
                return cl

    for cl in reversed(non_frame):
        outers, _ = _outers_and_holes(cl.layer_idx)
        if _is_text_layer_id(cl.layer_id) and len(outers) >= 2:
            return cl

    for cl in reversed(non_frame):
        outers, _ = _outers_and_holes(cl.layer_idx)
        if len(outers) >= 2:
            return cl

    return non_frame[-1]


def _verify_vm_dot_pairs(
    glyph_polys: Sequence[Polygon],
    dot_pairs: Sequence[Dict[str, Any]],
    *,
    min_dot_area_mm2: float = PUNCTUATION_MIN_DOT_AREA_MM2,
    min_dot_diam_mm: float = 1.15,
    min_gap_mm: float = 0.25,
    max_gap_mm: float = 5.0,
) -> List[Dict[str, Any]]:
    """Return any dot-paired glyphs ('!', '?', 'i', 'j', ':', ';') missing a valid paired dot (loose or stencil)."""
    if not dot_pairs:
        return []
    meta = []
    for p in glyph_polys:
        x0, y0, x1, y1 = p.bounds
        bw = float(x1 - x0)
        bh = float(y1 - y0)
        ins_d = _inscribed_width_mm(p, 0.5 * min(bw, bh)) if min(bw, bh) > 1e-4 else 0.0
        meta.append({
            "x0": float(x0),
            "y0": float(y0),
            "x1": float(x1),
            "y1": float(y1),
            "cx": 0.5 * float(x0 + x1),
            "cy": 0.5 * float(y0 + y1),
            "bw": bw,
            "bh": bh,
            "area": float(p.area),
            "ins_diam": ins_d,
        })

    max_h = max((m["bh"] for m in meta), default=1.0)
    tall_idxs = sorted(
        [
            i
            for i, m in enumerate(meta)
            if m["bh"] >= 0.45 * max_h
            and not (m["bh"] <= 3.2 and m["bh"] <= 1.30 * max(m["bw"], 1e-6) and m["bh"] < 0.62 * max_h)
        ],
        key=lambda i: meta[i]["cy"],
    ) or sorted(range(len(meta)), key=lambda i: meta[i]["cy"])

    bands: List[List[float]] = []
    lines: List[List[int]] = []
    band_bridge = 3.5 if max_h <= 4.5 else 0.0
    for idx in tall_idxs:
        y0, y1 = meta[idx]["y0"], meta[idx]["y1"]
        placed = False
        for b_i, band in enumerate(bands):
            if min(y1, band[1]) - max(y0, band[0]) > -band_bridge:
                band[0] = min(band[0], y0)
                band[1] = max(band[1], y1)
                lines[b_i].append(idx)
                placed = True
                break
        if not placed:
            bands.append([y0, y1])
            lines.append([idx])

    assigned = {i for ln in lines for i in ln}
    for idx in range(len(meta)):
        if idx in assigned:
            continue
        cy = meta[idx]["cy"]
        best_line = min(
            range(len(bands)),
            key=lambda b_i: 0.0 if bands[b_i][0] <= cy <= bands[b_i][1] else min(abs(cy - bands[b_i][0]), abs(cy - bands[b_i][1])),
        )
        lines[best_line].append(idx)

    cands: Dict[str, List[Tuple[float, int, int]]] = {"below": [], "above": [], "stacked": []}
    for ln in lines:
        ln_max_h = max((meta[i]["bh"] for i in ln), default=1.0)
        for a_pos in range(len(ln)):
            ia = ln[a_pos]
            for b_pos in range(a_pos + 1, len(ln)):
                ib = ln[b_pos]
                ma, mb = meta[ia], meta[ib]
                up_i, lo_i, mu, ml = (ia, ib, ma, mb) if ma["cy"] <= mb["cy"] else (ib, ia, mb, ma)
                dx = abs(mu["cx"] - ml["cx"])
                gap = ml["y0"] - mu["y1"]
                if dx > 2.0 or not (float(min_gap_mm) <= gap <= float(max_gap_mm)):
                    continue
                if ml["area"] >= float(min_dot_area_mm2) and ml["ins_diam"] >= float(min_dot_diam_mm) and (mu["bh"] >= ml["bh"] * 1.25 or mu["area"] >= ml["area"] * 1.35):
                    cands["below"].append((dx + 0.1 * gap, up_i, lo_i))
                if (
                    mu["area"] >= float(min_dot_area_mm2)
                    and mu["ins_diam"] >= float(min_dot_diam_mm)
                    and ml["bh"] >= 0.48 * ln_max_h
                    and (ml["bh"] >= mu["bh"] * 1.25 or ml["area"] >= mu["area"] * 1.30)
                ):
                    cands["above"].append((dx + 0.1 * gap, up_i, lo_i))
                min_h = max(1e-6, min(mu["bh"], ml["bh"]))
                max_h_pair = max(mu["bh"], ml["bh"])
                if (
                    mu["area"] >= float(min_dot_area_mm2)
                    and ml["area"] >= float(min_dot_area_mm2)
                    and mu["ins_diam"] >= float(min_dot_diam_mm)
                    and ml["ins_diam"] >= float(min_dot_diam_mm)
                    and (max_h_pair / min_h) <= 2.3
                    and ((mu["bh"] <= 0.65 * ln_max_h and ml["bh"] <= 0.65 * ln_max_h) or ln_max_h <= 4.5)
                ):
                    cands["stacked"].append((dx + 0.1 * gap + 0.6 * (max_h_pair / min_h - 1.0), up_i, lo_i))

    for rel in cands:
        cands[rel].sort(key=lambda item: item[0])

    used: Set[int] = set()
    missing: List[Dict[str, Any]] = []
    # Match compact stacked marks (':', ';') before 'above' ('i', 'j') so ';' is never stolen by a curved 'j'.
    ordered_dps = sorted(dot_pairs, key=lambda d: (0 if str(d.get("relation")) == "stacked" else 1, int(d.get("char_idx", 0))))
    for dp in ordered_dps:
        rel = str(dp["relation"])
        found = False
        for _score, up_i, lo_i in cands.get(rel, []):
            if up_i in used or lo_i in used:
                continue
            used.add(up_i)
            used.add(lo_i)
            found = True
            break
        if not found:
            missing.append(dict(dp))
    missing.sort(key=lambda d: int(d.get("char_idx", 0)))
    return missing


def _check_sheet_physics(
    compiled: _CompiledSVG,
    *,
    allow_multipiece_layers: Optional[Sequence[int]],
    pinned_tail: int,
    strict_cut_order: bool,
    text_layer_indices: Optional[Sequence[int]] = None,
    expected_text: Optional[str] = None,
) -> Tuple[List[VirtualCutFinding], Dict[str, Any], Dict[int, List[_RingRecord]], Dict[Tuple[Optional[int], str], Polygon]]:
    """Check 3: Sequential cut-order containment, double-cut kerf overlap, confetti/slivers, and mat-peel necks."""
    findings: List[VirtualCutFinding] = []
    allow_mp_set = {int(i) for i in (allow_multipiece_layers or ())}
    explicit_text_set = {int(i) for i in (text_layer_indices or ())}
    total_layers = len(compiled.cut_layers)

    rings_by_layer: Dict[int, List[_RingRecord]] = {}
    kept_geom_by_layer: Dict[Tuple[Optional[int], str], Polygon] = {}

    sep_outer_first = 0
    comp_outer_first = 0
    kerf_double_cuts = 0
    narrow_slit_warns = 0
    pinholes_exempted = 0
    text_counters_exempted = 0
    confetti_severe = 0
    confetti_warn = 0
    sliver_fail = 0
    sliver_warn = 0
    peel_fail = 0
    peel_warn = 0
    unexpected_islands = 0
    glyph_component_loss_count = 0

    w_mm_sheet = max(compiled.header_w_mm, compiled.vb_w_mm, 1.0)
    h_mm_sheet = max(compiled.header_h_mm, compiled.vb_h_mm, 1.0)
    canvas_area_mm2 = w_mm_sheet * h_mm_sheet

    for cl in compiled.cut_layers:
        rings = _build_layer_rings(cl)
        rings_by_layer[cl.layer_idx] = rings
        is_text_layer = (cl.layer_idx in explicit_text_set) or _is_text_layer_id(cl.layer_id)
        if not is_text_layer and cl.layer_idx > 0:
            # Also recognize untagged single-piece stencil plaques seated atop a solid horizontal plaque backing
            d0_cur = [r.poly for r in rings if r.depth == 0 and float(r.poly.area) >= 0.45]
            h1_cur = [r.poly for r in rings if r.depth == 1 and float(r.poly.area) >= 0.45]
            prev_rings = rings_by_layer.get(cl.layer_idx - 1, [])
            prev_o = [r.poly for r in prev_rings if r.depth % 2 == 0 and float(r.poly.area) >= 0.45]
            prev_h = [r.poly for r in prev_rings if r.depth % 2 == 1 and float(r.poly.area) >= 0.45]
            if (
                len(d0_cur) == 1
                and len(h1_cur) >= 2
                and len(prev_o) == 1
                and not prev_h
                and float(prev_o[0].area) < 0.45 * canvas_area_mm2
                and float(d0_cur[0].area) < 0.45 * canvas_area_mm2
            ):
                bx0, by0, bx1, by1 = prev_o[0].bounds
                tx0, ty0, tx1, ty1 = d0_cur[0].bounds
                pbw, pbh = float(bx1 - bx0), float(by1 - by0)
                if (
                    (bx0 - 2.5) <= tx0 and tx1 <= (bx1 + 2.5)
                    and (by0 - 2.5) <= ty0 and ty1 <= (by1 + 2.5)
                    and pbh > 1e-3 and (pbw / pbh) >= 1.8
                    and float(prev_o[0].area) / max(1e-3, pbw * pbh) >= 0.72
                ):
                    is_text_layer = True

        # 3a. Live sequential cut-order containment tracker
        for j, rj in enumerate(rings):
            p_idx = rj.parent_idx
            if p_idx is None:
                continue
            rp = rings[p_idx]
            # If enclosing positive shell executed BEFORE interior hole, host cardstock detached first!
            if (rp.depth % 2 == 0) and (p_idx < j):
                c = rj.poly.centroid
                if rp.subpath.path_idx != rj.subpath.path_idx:
                    sep_outer_first += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_CUT_ORDER_SEPARATE_OUTER_FIRST",
                            severity="ERROR",
                            check_group="3_sheet_physics",
                            layer_id=cl.layer_id,
                            x_mm=round(float(c.x), 3),
                            y_mm=round(float(c.y), 3),
                            message=(
                                f"Outer-before-inner cut order across separate <path> elements: "
                                f"outer shell subpath #{p_idx} severs sheet before interior hole #{j}."
                            ),
                        )
                    )
                else:
                    comp_outer_first += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_CUT_ORDER_COMPOUND_OUTER_FIRST",
                            severity="ERROR" if strict_cut_order else "WARN",
                            check_group="3_sheet_physics",
                            layer_id=cl.layer_id,
                            x_mm=round(float(c.x), 3),
                            y_mm=round(float(c.y), 3),
                            message=(
                                f"Outer-before-inner cut order in compound <path>: "
                                f"outer shell subpath #{p_idx} executes before interior hole #{j}."
                            ),
                        )
                    )

        # 3b. Double-cut kerf overlap & narrow slit proximity via Shapely STRtree
        chunks = _chunk_subpaths_for_proximity(cl, max_chunk_mm=2.0)
        if len(chunks) >= 2:
            c_geoms = [ch[5] for ch in chunks]
            tree = STRtree(c_geoms)
            pair_idxs = tree.query(c_geoms, predicate="dwithin", distance=VM_SLIT_PROXIMITY_WARN_MM)
            kerf_acc: Dict[Tuple[int, int], List[Any]] = {}
            slit_acc: Dict[Tuple[int, int], List[Any]] = {}

            for a_i, b_i in zip(pair_idxs[0], pair_idxs[1]):
                ia, ib = int(a_i), int(b_i)
                if ia >= ib:
                    continue
                spa, sa, ea, ta, ca, ga = chunks[ia]
                spb, sb, eb, tb, cb, gb = chunks[ib]
                arc_gap = _interval_arc_gap(sa, ea, sb, eb, ta, ca) if spa == spb else 1e9
                if spa == spb and arc_gap < 1.2:
                    continue
                d_min = float(ga.distance(gb))
                if d_min <= VM_KERF_OVERLAP_DIST_MM:
                    ov_len = float(ga.intersection(gb.buffer(VM_KERF_OVERLAP_DIST_MM)).length)
                    if ov_len > 1e-4:
                        key = (min(spa, spb), max(spa, spb))
                        np_a, np_b = nearest_points(ga, gb)
                        mid = (0.5 * (np_a.x + np_b.x), 0.5 * (np_a.y + np_b.y))
                        rec = kerf_acc.get(key)
                        if rec is None:
                            kerf_acc[key] = [ov_len, d_min, mid]
                        else:
                            rec[0] += ov_len
                            if d_min < rec[1]:
                                rec[1] = d_min
                                rec[2] = mid
                elif d_min < VM_SLIT_PROXIMITY_WARN_MM:
                    if spa == spb and arc_gap < 2.0:
                        continue
                    sl_len = float(ga.intersection(gb.buffer(VM_SLIT_PROXIMITY_WARN_MM)).length)
                    if sl_len > 1e-4:
                        key = (min(spa, spb), max(spa, spb))
                        np_a, np_b = nearest_points(ga, gb)
                        mid = (0.5 * (np_a.x + np_b.x), 0.5 * (np_a.y + np_b.y))
                        rec = slit_acc.get(key)
                        if rec is None:
                            slit_acc[key] = [sl_len, d_min, mid]
                        else:
                            rec[0] += sl_len
                            if d_min < rec[1]:
                                rec[1] = d_min
                                rec[2] = mid

            kerf_flagged_keys = set()
            for key, (ov_len, min_d, mid) in kerf_acc.items():
                if ov_len >= VM_KERF_OVERLAP_RUN_MM:
                    kerf_flagged_keys.add(key)
                    kerf_double_cuts += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_KERF_DOUBLE_CUT",
                            severity="ERROR",
                            check_group="3_sheet_physics",
                            layer_id=cl.layer_id,
                            x_mm=round(mid[0], 3),
                            y_mm=round(mid[1], 3),
                            measured=round(min_d, 3),
                            threshold=VM_KERF_OVERLAP_DIST_MM,
                            message=(
                                f"Double-cut overlapping kerf: cut paths separated by {min_d:.3f} mm over "
                                f"{ov_len:.2f} mm (<= {VM_KERF_OVERLAP_DIST_MM:.2f} mm)."
                            ),
                        )
                    )
            for key, (sl_len, min_d, mid) in slit_acc.items():
                if key in kerf_flagged_keys:
                    continue
                if sl_len >= VM_KERF_OVERLAP_RUN_MM:
                    narrow_slit_warns += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_NARROW_SLIT_WARN",
                            severity="WARN",
                            check_group="3_sheet_physics",
                            layer_id=cl.layer_id,
                            x_mm=round(mid[0], 3),
                            y_mm=round(mid[1], 3),
                            measured=round(min_d, 3),
                            threshold=VM_SLIT_PROXIMITY_WARN_MM,
                            message=(
                                f"Narrow non-adjacent cut slit {min_d:.3f} mm over {sl_len:.2f} mm "
                                f"(< {VM_SLIT_PROXIMITY_WARN_MM:.2f} mm)."
                            ),
                        )
                    )

        # 3c. Interior confetti & sliver audit (with corner registration pinhole exemption)
        outer_shells = [r.poly for r in rings if r.depth == 0]
        outer_corners: List[Tuple[float, float]] = []
        if outer_shells:
            u_bounds = unary_union(outer_shells).bounds
            outer_corners = [
                (u_bounds[0], u_bounds[1]),
                (u_bounds[2], u_bounds[1]),
                (u_bounds[0], u_bounds[3]),
                (u_bounds[2], u_bounds[3]),
            ]

        for rj in rings:
            if rj.depth % 2 != 1:
                continue
            area = float(rj.poly.area)
            perim = float(rj.poly.length)
            circ = (4.0 * math.pi * area) / (perim * perim) if perim > 1e-6 else 0.0
            c = rj.poly.centroid
            cx, cy = float(c.x), float(c.y)

            # Exempt verified corner 1.8 mm registration pinholes (~2.545 mm^2)
            corner_dist = min((math.hypot(cx - kx, cy - ky) for kx, ky in outer_corners), default=1e9)
            if (
                VM_PINHOLE_MIN_AREA_MM2 <= area <= VM_PINHOLE_MAX_AREA_MM2
                and circ >= VM_PINHOLE_MIN_CIRC
                and corner_dist <= VM_PINHOLE_CORNER_DIST_MM
            ):
                pinholes_exempted += 1
                continue

            # Exempt valid typography counter holes (A, B, D, O, P, Q, R, a, b, d, e, g, o, p, q, 0, 4, 6, 8, 9)
            # and stencil punctuation dot apertures (>= 1.50 mm², >= 1.25 mm) on text/stencil layers so automated VM
            # hardening never plugs genuine letter counters or stencil exclamation/question/colon dots.
            is_applique_glyph_counter = (
                len(outer_shells) >= 2
                and rj.parent_idx is not None
                and float(rings[rj.parent_idx].poly.area) <= 240.0
                and area >= 0.45
                and not rj.poly.buffer(-0.18, quad_segs=4).is_empty
            )
            if is_text_layer and (
                is_applique_glyph_counter
                or (
                    area >= TYPOGRAPHY_MIN_COUNTER_AREA_MM2
                    and not rj.poly.buffer(-(0.5 * TYPOGRAPHY_MIN_COUNTER_WIDTH_MM - 1e-3), quad_segs=4).is_empty
                )
                or (
                    area >= STENCIL_MIN_DOT_APERTURE_AREA_MM2
                    and not rj.poly.buffer(-(0.5 * STENCIL_MIN_DOT_APERTURE_DIAM_MM - 1e-3), quad_segs=4).is_empty
                )
            ):
                text_counters_exempted += 1
                continue

            is_severe_confetti = False
            if area < VM_CONFETTI_FAIL_AREA_MM2:
                is_severe_confetti = True
                confetti_severe += 1
                findings.append(
                    VirtualCutFinding(
                        code="VM_CONFETTI_SEVERE",
                        severity="ERROR",
                        check_group="3_sheet_physics",
                        layer_id=cl.layer_id,
                        x_mm=round(cx, 3),
                        y_mm=round(cy, 3),
                        measured=round(area, 3),
                        threshold=VM_CONFETTI_FAIL_AREA_MM2,
                        message=(
                            f"Severe interior waste confetti {area:.2f} mm² (< {VM_CONFETTI_FAIL_AREA_MM2:.2f} mm²) "
                            f"risks blade-housing or star-wheel jam."
                        ),
                    )
                )
            elif area < VM_CONFETTI_WARN_AREA_MM2:
                confetti_warn += 1
                findings.append(
                    VirtualCutFinding(
                        code="VM_CONFETTI_WASTE",
                        severity="WARN",
                        check_group="3_sheet_physics",
                        layer_id=cl.layer_id,
                        x_mm=round(cx, 3),
                        y_mm=round(cy, 3),
                        measured=round(area, 3),
                        threshold=VM_CONFETTI_WARN_AREA_MM2,
                        message=(
                            f"Small interior waste confetti {area:.2f} mm² (< {VM_CONFETTI_WARN_AREA_MM2:.2f} mm²)."
                        ),
                    )
                )

            if rj.poly.buffer(-0.5 * VM_SLIVER_FAIL_WIDTH_MM, quad_segs=4).is_empty:
                w_ins = _inscribed_width_mm(rj.poly, 0.5 * VM_SLIVER_FAIL_WIDTH_MM)
                sliver_fail += 1
                findings.append(
                    VirtualCutFinding(
                        code="VM_SLIVER_HAZARD",
                        severity="ERROR",
                        check_group="3_sheet_physics",
                        layer_id=cl.layer_id,
                        x_mm=round(cx, 3),
                        y_mm=round(cy, 3),
                        measured=round(w_ins, 3),
                        threshold=VM_SLIVER_FAIL_WIDTH_MM,
                        message=(
                            f"Narrow interior cutout sliver width {w_ins:.2f} mm (< {VM_SLIVER_FAIL_WIDTH_MM:.2f} mm)."
                        ),
                    )
                )
            elif (not is_severe_confetti) and rj.poly.buffer(-0.5 * VM_SLIVER_WARN_WIDTH_MM, quad_segs=4).is_empty:
                w_ins = _inscribed_width_mm(rj.poly, 0.5 * VM_SLIVER_WARN_WIDTH_MM)
                sliver_warn += 1
                findings.append(
                    VirtualCutFinding(
                        code="VM_SLIVER_HAZARD",
                        severity="WARN",
                        check_group="3_sheet_physics",
                        layer_id=cl.layer_id,
                        x_mm=round(cx, 3),
                        y_mm=round(cy, 3),
                        measured=round(w_ins, 3),
                        threshold=VM_SLIVER_WARN_WIDTH_MM,
                        message=(
                            f"Tight interior cutout sliver width {w_ins:.2f} mm (< {VM_SLIVER_WARN_WIDTH_MM:.2f} mm)."
                        ),
                    )
                )

        # 3d. Physical kept cardstock XOR reconstruction & post-cut mat-peel structural neck audit
        kept_geom: Any = Polygon()
        for rj in rings:
            kept_geom = kept_geom.symmetric_difference(rj.poly)
        if not kept_geom.is_valid:
            kept_geom = kept_geom.buffer(0)
        if not kept_geom.is_empty:
            pg_key = (id(cl.enclosing_pg) if cl.enclosing_pg is not None else None, cl.layer_id)
            kept_geom_by_layer[pg_key] = kept_geom
            if pg_key[0] is not None and (None, cl.layer_id) not in kept_geom_by_layer:
                kept_geom_by_layer[(None, cl.layer_id)] = kept_geom

        comps = [g for g in _iter_polygons(kept_geom) if g.area >= 0.05]
        is_allowed_mp = (cl.layer_idx in allow_mp_set) or (
            pinned_tail > 0 and cl.layer_idx >= max(0, total_layers - int(pinned_tail))
        )
        if len(comps) > 1 and not is_allowed_mp:
            unexpected_islands += len(comps) - 1
            smallest = min(comps, key=lambda g: g.area)
            sc = smallest.centroid
            findings.append(
                VirtualCutFinding(
                    code="VM_UNEXPECTED_ISLAND",
                    severity="ERROR",
                    check_group="3_sheet_physics",
                    layer_id=cl.layer_id,
                    x_mm=round(float(sc.x), 3),
                    y_mm=round(float(sc.y), 3),
                    measured=float(len(comps)),
                    threshold=1.0,
                    message=(
                        f"Layer produces {len(comps)} disconnected cardstock pieces on a non-appliqué sheet."
                    ),
                )
            )

        r_fail = 0.5 * VM_PEEL_NECK_FAIL_MM - 1e-3
        r_warn = 0.5 * VM_PEEL_NECK_WARN_MM - 1e-3
        for comp in comps:
            if comp.area < 4.0:
                continue
            reported_fail = False
            reported_warn = False

            # Direct boundary-to-boundary bridge distance check (hole-to-hole & hole-to-exterior)
            all_rings = [comp.exterior, *comp.interiors]
            if len(all_rings) >= 2:
                rtree = STRtree(all_rings)
                rpairs = rtree.query(all_rings, predicate="dwithin", distance=VM_PEEL_NECK_WARN_MM)
                for ra, rb in zip(rpairs[0], rpairs[1]):
                    ia, ib = int(ra), int(rb)
                    if ia >= ib:
                        continue
                    d_br = float(all_rings[ia].distance(all_rings[ib]))
                    np_a, np_b = nearest_points(all_rings[ia], all_rings[ib])
                    bx, by = 0.5 * (np_a.x + np_b.x), 0.5 * (np_a.y + np_b.y)
                    if d_br < VM_PEEL_NECK_FAIL_MM - 1e-3:
                        peel_fail += 1
                        reported_fail = True
                        findings.append(
                            VirtualCutFinding(
                                code="VM_PEEL_NECK_FAIL",
                                severity="ERROR",
                                check_group="3_sheet_physics",
                                layer_id=cl.layer_id,
                                x_mm=round(bx, 3),
                                y_mm=round(by, 3),
                                measured=round(d_br, 3),
                                threshold=VM_PEEL_NECK_FAIL_MM,
                                message=(
                                    f"Cardstock bridge width {d_br:.2f} mm fails mat-peel floor "
                                    f"(< {VM_PEEL_NECK_FAIL_MM:.2f} mm)."
                                ),
                            )
                        )
                    elif d_br < VM_PEEL_NECK_WARN_MM - 1e-3:
                        peel_warn += 1
                        reported_warn = True
                        findings.append(
                            VirtualCutFinding(
                                code="VM_PEEL_NECK_WARN",
                                severity="WARN",
                                check_group="3_sheet_physics",
                                layer_id=cl.layer_id,
                                x_mm=round(bx, 3),
                                y_mm=round(by, 3),
                                measured=round(d_br, 3),
                                threshold=VM_PEEL_NECK_WARN_MM,
                                message=(
                                    f"Tight cardstock bridge width {d_br:.2f} mm (< {VM_PEEL_NECK_WARN_MM:.2f} mm)."
                                ),
                            )
                        )

            # Erosion split & self-pinch neck check (catches barbell waists & single-ring pinches)
            eroded_fail = comp.buffer(-r_fail, quad_segs=4)
            fail_parts = [g for g in _iter_polygons(eroded_fail) if g.area >= 0.25]
            n_holes_before = len(comp.interiors)
            n_holes_after_fail = sum(len(g.interiors) for g in fail_parts)
            if not reported_fail and (len(fail_parts) != 1 or n_holes_after_fail < n_holes_before):
                peel_fail += 1
                reported_fail = True
                if len(fail_parts) >= 2:
                    pa, pb = nearest_points(fail_parts[0], fail_parts[1])
                    fx, fy = 0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y)
                else:
                    pt = comp.representative_point()
                    fx, fy = float(pt.x), float(pt.y)
                findings.append(
                    VirtualCutFinding(
                        code="VM_PEEL_NECK_FAIL",
                        severity="ERROR",
                        check_group="3_sheet_physics",
                        layer_id=cl.layer_id,
                        x_mm=round(fx, 3),
                        y_mm=round(fy, 3),
                        measured=round(2.0 * r_fail, 3),
                        threshold=VM_PEEL_NECK_FAIL_MM,
                        message=(
                            f"Post-cut mat-peel erosion at {VM_PEEL_NECK_FAIL_MM:.2f} mm fractures kept shape "
                            f"(components: 1->{len(fail_parts)}, holes: {n_holes_before}->{n_holes_after_fail})."
                        ),
                    )
                )
            elif not reported_fail and not reported_warn:
                eroded_warn = comp.buffer(-r_warn, quad_segs=4)
                warn_parts = [g for g in _iter_polygons(eroded_warn) if g.area >= 0.25]
                n_holes_after_warn = sum(len(g.interiors) for g in warn_parts)
                if len(warn_parts) != 1 or n_holes_after_warn < n_holes_before:
                    peel_warn += 1
                    if len(warn_parts) >= 2:
                        pa, pb = nearest_points(warn_parts[0], warn_parts[1])
                        wx, wy = 0.5 * (pa.x + pb.x), 0.5 * (pa.y + pb.y)
                    else:
                        pt = comp.representative_point()
                        wx, wy = float(pt.x), float(pt.y)
                    findings.append(
                        VirtualCutFinding(
                            code="VM_PEEL_NECK_WARN",
                            severity="WARN",
                            check_group="3_sheet_physics",
                            layer_id=cl.layer_id,
                            x_mm=round(wx, 3),
                            y_mm=round(wy, 3),
                            measured=round(2.0 * r_warn, 3),
                            threshold=VM_PEEL_NECK_WARN_MM,
                            message=(
                                f"Post-cut mat-peel neck sits within warning margin (< {VM_PEEL_NECK_WARN_MM:.2f} mm)."
                            ),
                        )
                    )

    # 3e. Typography glyph component count & punctuation dot-pair integrity (both stencil-window & loose letters)
    clean_expected_text = " ".join(str(expected_text or "").strip().split())
    if clean_expected_text and compiled.cut_layers:
        t_cl = _select_vm_text_layer(compiled, rings_by_layer, explicit_text_set)
        if t_cl is not None:
            text_spec = expected_text_component_spec(clean_expected_text)
            req_outer_cc = int(text_spec["expected_outer_cc"])
            req_dot_pairs = list(text_spec["dot_pairs"])
            t_rings = rings_by_layer.get(t_cl.layer_idx, [])
            t_outers = [r.poly for r in t_rings if r.depth % 2 == 0 and float(r.poly.area) >= 0.45]
            t_d0_outers = [r.poly for r in t_rings if r.depth == 0 and float(r.poly.area) >= 0.45]
            t_holes = [r.poly for r in t_rings if r.depth % 2 == 1 and float(r.poly.area) >= 0.45]
            is_stencil = bool(_STENCIL_ID_RE.search(t_cl.layer_id or "")) or (
                len(t_d0_outers) == 1 and len(t_holes) >= 2
            )

            if is_stencil:
                if len(t_outers) != 1:
                    glyph_component_loss_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_GLYPH_COMPONENT_LOSS",
                            severity="ERROR",
                            check_group="3_sheet_physics",
                            layer_id=t_cl.layer_id,
                            measured=float(len(t_outers)),
                            threshold=1.0,
                            message=(
                                f"Stencil text plaque '{t_cl.layer_id}' has {len(t_outers)} outer pieces "
                                f"for expected text '{clean_expected_text}' (expected 1 single piece with zero detached counter islands)."
                            ),
                        )
                    )
                if len(t_holes) < req_outer_cc:
                    glyph_component_loss_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_GLYPH_COMPONENT_LOSS",
                            severity="ERROR",
                            check_group="3_sheet_physics",
                            layer_id=t_cl.layer_id,
                            measured=float(len(t_holes)),
                            threshold=float(req_outer_cc),
                            message=(
                                f"Stencil text plaque '{t_cl.layer_id}' has {len(t_holes)}/{req_outer_cc} glyph cutout apertures "
                                f"for expected text '{clean_expected_text}' (missing glyph/dot aperture or fused letters)."
                            ),
                        )
                    )
                missing_dots = _verify_vm_dot_pairs(
                    t_holes,
                    req_dot_pairs,
                    min_dot_area_mm2=STENCIL_MIN_DOT_APERTURE_AREA_MM2,
                    min_dot_diam_mm=STENCIL_MIN_DOT_APERTURE_DIAM_MM,
                    min_gap_mm=STENCIL_MIN_WEB_GAP_MM,
                )
                for md in missing_dots:
                    glyph_component_loss_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_GLYPH_COMPONENT_LOSS",
                            severity="ERROR",
                            check_group="3_sheet_physics",
                            layer_id=t_cl.layer_id,
                            measured=float(len(req_dot_pairs) - len(missing_dots)),
                            threshold=float(len(req_dot_pairs)),
                            message=(
                                f"Missing stencil punctuation dot/tittle aperture for '{md['char']}' ({md['relation']}) "
                                f"in expected text '{clean_expected_text}' on layer '{t_cl.layer_id}'."
                            ),
                        )
                    )
            else:
                missing_dots = _verify_vm_dot_pairs(t_outers, req_dot_pairs)
                if len(t_outers) < req_outer_cc:
                    glyph_component_loss_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_GLYPH_COMPONENT_LOSS",
                            severity="ERROR",
                            check_group="3_sheet_physics",
                            layer_id=t_cl.layer_id,
                            measured=float(len(t_outers)),
                            threshold=float(req_outer_cc),
                            message=(
                                f"Text layer '{t_cl.layer_id}' has {len(t_outers)}/{req_outer_cc} outer glyph components "
                                f"for expected text '{clean_expected_text}' (missing glyph or fused letters)."
                            ),
                        )
                    )
                for md in missing_dots:
                    glyph_component_loss_count += 1
                    findings.append(
                        VirtualCutFinding(
                            code="VM_GLYPH_COMPONENT_LOSS",
                            severity="ERROR",
                            check_group="3_sheet_physics",
                            layer_id=t_cl.layer_id,
                            measured=float(len(req_dot_pairs) - len(missing_dots)),
                            threshold=float(len(req_dot_pairs)),
                            message=(
                                f"Missing punctuation dot/tittle for '{md['char']}' ({md['relation']}) "
                                f"in expected text '{clean_expected_text}' on layer '{t_cl.layer_id}'."
                            ),
                        )
                    )

    metrics = {
        "separate_outer_before_inner_count": sep_outer_first,
        "compound_outer_before_inner_count": comp_outer_first,
        "outer_before_inner_count": sep_outer_first + comp_outer_first,
        "kerf_double_cut_count": kerf_double_cuts,
        "narrow_slit_warn_count": narrow_slit_warns,
        "pinholes_exempted": pinholes_exempted,
        "text_counters_exempted": text_counters_exempted,
        "confetti_severe_count": confetti_severe,
        "confetti_warn_count": confetti_warn,
        "sliver_fail_count": sliver_fail,
        "sliver_warn_count": sliver_warn,
        "peel_neck_fail_count": peel_fail,
        "peel_neck_warn_count": peel_warn,
        "unexpected_island_count": unexpected_islands,
        "glyph_component_loss_count": glyph_component_loss_count,
    }
    return findings, metrics, rings_by_layer, kept_geom_by_layer


def _check_design_space_contract(
    compiled: _CompiledSVG,
    rings_by_layer: Dict[int, List[_RingRecord]],
    kept_geom_by_layer: Dict[Tuple[Optional[int], str], Polygon],
) -> Tuple[List[VirtualCutFinding], Dict[str, Any]]:
    """Check 4: Joy Xtra envelope, winding safety, SVG traps, pen contract, mat scatter, and cut budgets."""
    findings: List[VirtualCutFinding] = []

    # 4a. Envelope & negative coordinates
    gx0 = gy0 = gx1 = gy1 = 0.0
    if compiled.geom_bounds_mm is not None:
        gx0, gy0, gx1, gy1 = compiled.geom_bounds_mm
    eff_w = max(compiled.header_w_mm, gx1 - min(0.0, gx0))
    eff_h = max(compiled.header_h_mm, gy1 - min(0.0, gy0))
    if eff_w > JOY_XTRA_MAX_W_MM + 0.05 or eff_h > JOY_XTRA_MAX_H_MM + 0.05:
        findings.append(
            VirtualCutFinding(
                code="VM_ENVELOPE_EXCEEDED",
                severity="ERROR",
                check_group="4_design_space_contract",
                layer_id="SVG",
                measured=round(max(eff_w, eff_h), 2),
                threshold=JOY_XTRA_MAX_W_MM if eff_w > JOY_XTRA_MAX_W_MM + 0.05 else JOY_XTRA_MAX_H_MM,
                message=(
                    f"Design dimensions {eff_w:.2f} × {eff_h:.2f} mm exceed Joy Xtra cuttable envelope "
                    f"({JOY_XTRA_MAX_W_MM:.2f} × {JOY_XTRA_MAX_H_MM:.2f} mm)."
                ),
            )
        )
    if compiled.geom_bounds_mm is not None and (gx0 < -0.10 or gy0 < -0.10):
        findings.append(
            VirtualCutFinding(
                code="VM_NEGATIVE_COORDS",
                severity="ERROR",
                check_group="4_design_space_contract",
                layer_id="SVG",
                x_mm=round(gx0, 3),
                y_mm=round(gy0, 3),
                measured=round(min(gx0, gy0), 3),
                threshold=-0.10,
                message=f"Geometry extends into negative coordinates ({gx0:.2f}, {gy0:.2f}) mm.",
            )
        )

    # 4b. Winding safety (evenodd vs nonzero same-sign hole traps)
    for cl in compiled.cut_layers:
        rings = rings_by_layer.get(cl.layer_idx, [])
        for rj in rings:
            p_idx = rj.parent_idx
            if p_idx is None:
                continue
            rp = rings[p_idx]
            if rp.subpath.path_idx != rj.subpath.path_idx:
                continue
            same_sign = (rp.signed_area > 0.0 and rj.signed_area > 0.0) or (
                rp.signed_area < 0.0 and rj.signed_area < 0.0
            )
            if same_sign:
                c = rj.poly.centroid
                fr = rj.subpath.fill_rule
                code = "VM_WINDING_EVENODD_TRAP" if fr == "evenodd" else "VM_WINDING_SAME_SIGN"
                findings.append(
                    VirtualCutFinding(
                        code=code,
                        severity="ERROR",
                        check_group="4_design_space_contract",
                        layer_id=cl.layer_id,
                        x_mm=round(float(c.x), 3),
                        y_mm=round(float(c.y), 3),
                        message=(
                            f"Hole subpath #{rj.subpath.subpath_idx} has same winding sign as parent shell "
                            f"under fill-rule='{fr}' (Design Space ignores evenodd and fills/corrupts hole)."
                        ),
                    )
                )

        # 4c. Mat auto-rearrangement scatter trap (>1 unmerged cut <path> siblings without AttachedGraphic)
        if cl.path_count > 1 and not cl.enclosing_attached:
            findings.append(
                VirtualCutFinding(
                    code="VM_MAT_SCATTER_RISK",
                    severity="ERROR",
                    check_group="4_design_space_contract",
                    layer_id=cl.layer_id,
                    measured=float(cl.path_count),
                    threshold=1.0,
                    message=(
                        f"Layer '{cl.layer_id}' has {cl.path_count} unmerged cut <path> siblings without "
                        f"AttachedGraphic; Design Space Make-It will auto-scatter them on the mat."
                    ),
                )
            )

    # 4d. Unsupported SVG traps & raw transform risks
    seen_traps = set()
    for trap_kind, node_lbl in compiled.trap_tags:
        key = (trap_kind, node_lbl)
        if key in seen_traps:
            continue
        seen_traps.add(key)
        findings.append(
            VirtualCutFinding(
                code="VM_UNSUPPORTED_SVG_TRAP",
                severity="ERROR",
                check_group="4_design_space_contract",
                layer_id=node_lbl,
                message=f"Unsupported Design Space SVG construct '<{trap_kind}>' on '{node_lbl}'.",
            )
        )
    for t_node in compiled.transform_nodes[:10]:
        findings.append(
            VirtualCutFinding(
                code="VM_TRANSFORM_RISK",
                severity="WARN",
                check_group="4_design_space_contract",
                layer_id=t_node,
                message=f"Raw SVG transform= attribute on '{t_node}' risks Design Space matrix drift.",
            )
        )

    # 4e. Pen operation contract (nib width, official catalog hex, AttachedGraphic/Draw tag, containment, edge drift)
    sheet_w = max(compiled.header_w_mm, compiled.vb_w_mm, 1.0)
    sheet_h = max(compiled.header_h_mm, compiled.vb_h_mm, 1.0)
    sheet_box = box(-_PEN_OFF_SHEET_TOL_MM, -_PEN_OFF_SHEET_TOL_MM, sheet_w + _PEN_OFF_SHEET_TOL_MM, sheet_h + _PEN_OFF_SHEET_TOL_MM)

    for pl in compiled.pen_layers:
        if not pl.stroke_widths_mm:
            findings.append(
                VirtualCutFinding(
                    code="VM_PEN_NIB_MISMATCH",
                    severity="ERROR",
                    check_group="4_design_space_contract",
                    layer_id=pl.pen_id,
                    measured=0.0,
                    threshold=_PEN_NIB_TARGET_MM,
                    message="Pen draw layer missing required 0.40 mm (1.1338582677165354pt) stroke-width.",
                )
            )
        else:
            for sw_mm in pl.stroke_widths_mm:
                if sw_mm is None or abs(float(sw_mm) - _PEN_NIB_TARGET_MM) > _PEN_NIB_TOL_MM:
                    findings.append(
                        VirtualCutFinding(
                            code="VM_PEN_NIB_MISMATCH",
                            severity="ERROR",
                            check_group="4_design_space_contract",
                            layer_id=pl.pen_id,
                            measured=round(float(sw_mm), 4) if sw_mm is not None else 0.0,
                            threshold=_PEN_NIB_TARGET_MM,
                            message=(
                                f"Pen stroke-width {sw_mm if sw_mm is not None else 0.0:.4f} mm != "
                                f"{_PEN_NIB_TARGET_MM:.2f} mm Joy Fine-Point nib (causes Make-It pen block)."
                            ),
                        )
                    )
                    break

        bad_hex = None
        for hx in pl.stroke_hexes:
            nh = _norm_hex(hx)
            if nh is None or nh not in _OFFICIAL_PEN_HEXES:
                bad_hex = hx or "<missing>"
                break
        if bad_hex is not None or not pl.stroke_hexes:
            findings.append(
                VirtualCutFinding(
                    code="VM_PEN_COLOR_UNOFFICIAL",
                    severity="ERROR",
                    check_group="4_design_space_contract",
                    layer_id=pl.pen_id,
                    message=(
                        f"Pen ink color '{bad_hex or '<missing>'}' is not in the 31 official "
                        f"Cricut Joy Xtra 0.40 mm Fine-Point Pen catalog."
                    ),
                )
            )

        pg_key = (id(pl.enclosing_pg) if pl.enclosing_pg is not None else None, pl.host_id)
        host_geom = kept_geom_by_layer.get(pg_key)
        if host_geom is None and pl.host_id:
            host_geom = kept_geom_by_layer.get((None, pl.host_id))

        if (not pl.has_attached_graphic) or (not pl.has_draw_tag) or (host_geom is None):
            reasons = []
            if not pl.has_attached_graphic:
                reasons.append("missing AttachedGraphic container")
            if not pl.has_draw_tag:
                reasons.append("missing Draw operation tag")
            if host_geom is None:
                reasons.append(f"unresolved host cut layer '{pl.host_id}'")
            findings.append(
                VirtualCutFinding(
                    code="VM_PEN_UNATTACHED",
                    severity="ERROR",
                    check_group="4_design_space_contract",
                    layer_id=pl.pen_id,
                    message="Pen draw layer violates attachment contract: " + ", ".join(reasons) + ".",
                )
            )

        if host_geom is not None and not host_geom.is_empty:
            host_allowed = host_geom.buffer(_PEN_OFF_SHEET_TOL_MM).intersection(sheet_box)
            host_prep = shp_prep(host_allowed) if not host_allowed.is_empty else None
            host_boundary = host_geom.boundary
            off_sheet_emitted = False
            drift_warn_emitted = False
            for sp in pl.subpaths:
                pts = _sample_subpath_polyline_mm(sp, cubic_step_mm=0.20)
                if not pts:
                    continue
                geom_p = Point(pts[0]) if len(pts) == 1 else LineString(pts)
                if host_prep is None or not host_prep.covers(geom_p):
                    if not off_sheet_emitted:
                        off_sheet_emitted = True
                        bad_pt = next((p for p in pts if host_prep is None or not host_prep.covers(Point(p))), pts[0])
                        findings.append(
                            VirtualCutFinding(
                                code="VM_PEN_OFF_SHEET",
                                severity="ERROR",
                                check_group="4_design_space_contract",
                                layer_id=pl.pen_id,
                                x_mm=round(bad_pt[0], 3),
                                y_mm=round(bad_pt[1], 3),
                                message=(
                                    f"Pen stroke extends outside paired host cut sheet '{pl.host_id}' "
                                    f"(+ {_PEN_OFF_SHEET_TOL_MM:.2f} mm tolerance)."
                                ),
                            )
                        )
                elif not drift_warn_emitted:
                    d_edge = float(geom_p.distance(host_boundary))
                    if d_edge < VM_PEN_EDGE_INSET_WARN_MM - 1e-3:
                        drift_warn_emitted = True
                        p_on_pen, _ = nearest_points(geom_p, host_boundary)
                        findings.append(
                            VirtualCutFinding(
                                code="VM_PEN_EDGE_DRIFT_WARN",
                                severity="WARN",
                                check_group="4_design_space_contract",
                                layer_id=pl.pen_id,
                                x_mm=round(float(p_on_pen.x), 3),
                                y_mm=round(float(p_on_pen.y), 3),
                                measured=round(d_edge, 3),
                                threshold=VM_PEN_EDGE_INSET_WARN_MM,
                                message=(
                                    f"Pen stroke passes {d_edge:.2f} mm from host cut edge "
                                    f"(< {VM_PEN_EDGE_INSET_WARN_MM:.2f} mm Joy Xtra single-clamp swap drift inset)."
                                ),
                            )
                        )

    # 4f. Physical payload & Joy Xtra cut-time / lift budgets
    cut_path_m = (compiled.total_cut_mm + compiled.total_pen_mm) / 1000.0
    est_cut_min_raw = estimate_cut_time_min_raw(cut_path_m, compiled.total_plunges, max(1, compiled.mats_est))
    est_cut_min = estimate_cut_time_min(cut_path_m, compiled.total_plunges, max(1, compiled.mats_est))
    if compiled.svg_bytes > SVG_MAX_BYTES:
        findings.append(
            VirtualCutFinding(
                code="VM_SVG_PAYLOAD_EXCEEDED",
                severity="ERROR",
                check_group="4_design_space_contract",
                layer_id="SVG",
                measured=round(compiled.svg_bytes / 1024.0, 2),
                threshold=round(SVG_MAX_BYTES / 1024.0, 1),
                message=f"SVG payload {compiled.svg_bytes / 1024.0:.1f} KB exceeds {SVG_MAX_BYTES / 1024.0:.1f} KB limit.",
            )
        )
    if compiled.total_plunges > BLADE_LIFTS_MAX:
        findings.append(
            VirtualCutFinding(
                code="VM_BLADE_LIFTS_EXCEEDED",
                severity="ERROR",
                check_group="4_design_space_contract",
                layer_id="SVG",
                measured=float(compiled.total_plunges),
                threshold=float(BLADE_LIFTS_MAX),
                message=f"Total tool plunges ({compiled.total_plunges}) exceed Joy Xtra limit ({BLADE_LIFTS_MAX}).",
            )
        )
    if est_cut_min_raw > CUT_TIME_MAX_MIN:
        findings.append(
            VirtualCutFinding(
                code="VM_CUT_TIME_EXCEEDED",
                severity="ERROR",
                check_group="4_design_space_contract",
                layer_id="SVG",
                measured=round(est_cut_min_raw, 2),
                threshold=CUT_TIME_MAX_MIN,
                message=f"Estimated Joy Xtra cut time {est_cut_min_raw:.1f} min exceeds {CUT_TIME_MAX_MIN:.1f} min limit.",
            )
        )

    # 4g. Design Space SVG import structure, layer ordering, PenGroup pairing, and mat color separation
    ds_report: Optional[Dict[str, Any]] = None
    if compiled.svg_text:
        ds_report = validate_svg_design_space_import(
            compiled.svg_text,
            require_cricut_attrs=False,
        )
        for iss in ds_report.get("issues") or []:
            sev = str(iss.get("severity") or "ERROR").upper()
            raw_code = str(iss.get("code") or "DS_CONTRACT_ERROR").strip()
            vm_code = raw_code if raw_code.startswith("VM_") else f"VM_{raw_code}"
            findings.append(
                VirtualCutFinding(
                    code=vm_code,
                    severity="WARN" if sev == "WARN" else "ERROR",
                    check_group="4_design_space_contract",
                    layer_id=str(iss.get("layer_id") or "SVG"),
                    message=str(iss.get("message") or raw_code),
                )
            )

    metrics = {
        "envelope_w_mm": round(eff_w, 2),
        "envelope_h_mm": round(eff_h, 2),
        "svg_kb": round(compiled.svg_bytes / 1024.0, 2),
        "est_cut_min": est_cut_min,
        "duplicate_ids": compiled.duplicate_ids,
        "hidden_cut_count": compiled.hidden_cut_count,
        "hidden_pen_count": compiled.hidden_pen_count,
        "design_space_import": ds_report,
    }
    return findings, metrics


def run_virtual_cricut(
    svg_path: Union[str, Path],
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
    run_wasm: Optional[bool] = None,
    text_layer_indices: Optional[Sequence[int]] = None,
    expected_text: Optional[str] = None,
) -> VirtualCutReport:
    """Execute the full 4-check deterministic Virtual Cricut Machine simulation on a Joy Xtra SVG."""
    t0 = time.perf_counter()
    compiled, parse_findings = compile_svg_to_bytecode(svg_path)
    if compiled is None:
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        err_cnt = sum(1 for f in parse_findings if f.severity == "ERROR")
        return VirtualCutReport(
            svg_path=str(svg_path) if not (isinstance(svg_path, str) and svg_path.lstrip().startswith("<")) else "<inline_svg>",
            passed=False,
            error_count=err_cnt,
            warn_count=0,
            info_count=0,
            checks={
                "1_wasm_parity": False,
                "2_blade_kinematics": False,
                "3_sheet_physics": False,
                "4_design_space_contract": False,
            },
            metrics={"wasm_verified": False},
            findings=parse_findings,
            bytecode_op_count=0,
            elapsed_ms=elapsed_ms,
            trust_score=0.0,
            machine_stats={},
        )

    f1, m1 = _check_wasm_parity(
        compiled,
        svg_input=svg_path,
        target_w_mm=target_w_mm,
        target_h_mm=target_h_mm,
        expect_pen=expect_pen,
        wasm_audit_fn=wasm_audit_fn,
        wasm_row=wasm_row,
        run_wasm=run_wasm,
    )
    f2, m2 = _check_blade_kinematics(compiled)
    resolved_mp = sorted(
        _resolve_allow_multipiece_layers(
            compiled,
            svg_input=svg_path,
            allow_multipiece_layers=allow_multipiece_layers,
            pinned_tail=int(pinned_tail),
        )
    )
    f3, m3, rings_by_layer, kept_geom_by_layer = _check_sheet_physics(
        compiled,
        allow_multipiece_layers=resolved_mp,
        pinned_tail=int(pinned_tail),
        strict_cut_order=bool(strict_cut_order),
        text_layer_indices=text_layer_indices,
        expected_text=expected_text,
    )
    f4, m4 = _check_design_space_contract(compiled, rings_by_layer, kept_geom_by_layer)

    all_findings = parse_findings + f1 + f2 + f3 + f4
    error_count = sum(1 for f in all_findings if f.severity == "ERROR")
    warn_count = sum(1 for f in all_findings if f.severity == "WARN")
    info_count = sum(1 for f in all_findings if f.severity == "INFO")

    def _group_ok(group_findings: List[VirtualCutFinding]) -> bool:
        if strict_warnings:
            return all(f.severity not in ("ERROR", "WARN") for f in group_findings)
        return all(f.severity != "ERROR" for f in group_findings)

    checks = {
        "1_wasm_parity": _group_ok(f1),
        "2_blade_kinematics": _group_ok(f2),
        "3_sheet_physics": _group_ok(f3),
        "4_design_space_contract": _group_ok(parse_findings + f4),
    }
    passed = (error_count == 0 and warn_count == 0) if strict_warnings else (error_count == 0)

    raw_score = 100.0 - 20.0 * error_count - 3.0 * warn_count
    if error_count > 0:
        raw_score = min(raw_score, 59.0)
    trust_score = round(max(0.0, min(100.0, raw_score)), 1)

    total_cut_subpaths = sum(len(cl.subpaths) for cl in compiled.cut_layers)
    mats_count = int(m1.get("wasm_mats", compiled.mats_est))
    machine_stats: Dict[str, Any] = {
        "cut_layers": len(compiled.cut_layers),
        "pen_layers": len(compiled.pen_layers),
        "mats": mats_count,
        "total_subpaths": total_cut_subpaths,
        "total_cut_mm": round(compiled.total_cut_mm, 2),
        "total_pen_mm": round(compiled.total_pen_mm, 2),
        "total_travel_mm": round(compiled.total_travel_mm, 2),
        "blade_plunges": compiled.total_plunges,
        "est_cut_min": m4["est_cut_min"],
        "max_swivel_torque_deg": m2["max_swivel_torque_deg"],
        "min_corner_angle_deg": m2["min_corner_angle_deg"],
        "svg_kb": m4["svg_kb"],
    }

    metrics: Dict[str, Any] = {}
    metrics.update(m1)
    metrics.update(m2)
    metrics.update(m3)
    metrics.update(m4)
    metrics["cut_layers"] = len(compiled.cut_layers)
    metrics["pen_layers"] = len(compiled.pen_layers)
    metrics["mats"] = mats_count
    metrics["total_cut_mm"] = round(compiled.total_cut_mm, 2)
    metrics["total_travel_mm"] = round(compiled.total_travel_mm, 2)
    metrics["blade_plunges"] = compiled.total_plunges
    metrics["trust_score"] = trust_score

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return VirtualCutReport(
        svg_path=compiled.svg_label,
        passed=passed,
        error_count=error_count,
        warn_count=warn_count,
        info_count=info_count,
        checks=checks,
        metrics=metrics,
        findings=all_findings,
        bytecode_op_count=len(compiled.bytecode),
        elapsed_ms=elapsed_ms,
        trust_score=trust_score,
        machine_stats=machine_stats,
    )


simulate_virtual_cricut = run_virtual_cricut
simulate_virtual_cricut_cut = run_virtual_cricut
