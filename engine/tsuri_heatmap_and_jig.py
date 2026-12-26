"""Computes morphological Tsuri bridge stress heatmaps for 1:1 Joy Xtra SVGs and compiles 0.000 mm calibrated 90-degree corner registration stacking jigs."""
from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from contracts import (
    JOY_XTRA_MAX_H_MM,
    JOY_XTRA_MAX_W_MM,
    MM_PER_PT,
    PT_PER_MM,
    PUNCTUATION_MIN_DOT_AREA_MM2,
    VM_PEEL_NECK_FAIL_MM,
    VM_PINHOLE_CORNER_DIST_MM,
    VM_PINHOLE_MAX_AREA_MM2,
    VM_PINHOLE_MIN_AREA_MM2,
)

AffineMat = Tuple[float, float, float, float, float, float]
IDENTITY_MAT: AffineMat = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)

JIG_BUMPER_RAIL_W_MM = 18.0
JIG_BASE_APRON_W_MM = 44.0
JIG_TOP_CAP_W_MM = 16.0
JIG_TOP_CAP_TRIM_MM = 10.0
JIG_PINHOLE_RADIUS_MM = 1.10
JIG_PINHOLE_CENTERLINE_MM = 8.5
JIG_MAX_ENVELOPE_W_MM = 200.0
JIG_MAX_ENVELOPE_H_MM = 260.0

_SKIP_TAGS = frozenset({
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
_SHAPE_TAGS = frozenset({"path", "rect", "circle", "ellipse", "polygon"})
_WS_COMMA_RE = re.compile(r"[\s,]+")
_CMD_RE = re.compile(r"[MLHVCSQTAZmlhvcsqtaz]")
_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_FLAG_RE = re.compile(r"[01]")
_LEN_RE = re.compile(r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*(mm|cm|in|pt|px)?\s*$", re.I)
_VB_RE = re.compile(
    r"^\s*([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[\s,]+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[\s,]+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[\s,]+"
    r"([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)\s*$"
)
_TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_STYLE_PROP_RE = re.compile(r"([a-zA-Z_-]+)\s*:\s*([^;]+)")
_HEX6_SEARCH_RE = re.compile(r"#([0-9A-Fa-f]{6})\b")
_HEX3_SEARCH_RE = re.compile(r"#([0-9A-Fa-f]{3})\b")
_TEXT_LAYER_ID_RE = re.compile(
    r"(?:^|_)(?:flatglue|bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)
_STRUCT_SINGLE_ID_RE = re.compile(r"(?:^|_)(?:foam|base|frame|led)(?:_|$)", re.IGNORECASE)
_EXPLICIT_TEXT_ID_RE = re.compile(
    r"(?:^|_)(?:bannerstencil|greetingstencil|stenciltext|stencil|banner|greeting|text|letters?)(?:_|$)",
    re.IGNORECASE,
)


def _local_tag(el: ET.Element) -> str:
    return el.tag.rsplit("}", 1)[-1].lower() if isinstance(el.tag, str) else ""


def _cricut_attr(el: ET.Element, local_name: str) -> str:
    target = f"}}{local_name}".lower()
    prefixed = f"cricut:{local_name.lower()}"
    for key, val in el.attrib.items():
        k_low = key.lower()
        if k_low.endswith(target) or k_low == prefixed:
            return str(val or "").strip().strip("'\"")
    return ""


def _parse_style(el: ET.Element) -> Dict[str, str]:
    raw = el.attrib.get("style")
    if not raw:
        return {}
    return {m.group(1).strip().lower(): m.group(2).strip() for m in _STYLE_PROP_RE.finditer(raw)}


def _is_hidden(el: ET.Element, st: Dict[str, str]) -> bool:
    disp = st.get("display", el.attrib.get("display", "")).strip().lower()
    vis = st.get("visibility", el.attrib.get("visibility", "")).strip().lower()
    op = st.get("opacity", el.attrib.get("opacity", "")).strip()
    if disp == "none" or vis in ("hidden", "collapse"):
        return True
    if op:
        try:
            if float(op.rstrip("%")) <= 0.0:
                return True
        except ValueError:
            pass
    return False


def _mul_affine(m1: AffineMat, m2: AffineMat) -> AffineMat:
    return (
        m1[0] * m2[0] + m1[2] * m2[1],
        m1[1] * m2[0] + m1[3] * m2[1],
        m1[0] * m2[2] + m1[2] * m2[3],
        m1[1] * m2[2] + m1[3] * m2[3],
        m1[0] * m2[4] + m1[2] * m2[5] + m1[4],
        m1[1] * m2[4] + m1[3] * m2[5] + m1[5],
    )


def _parse_transform(t_str: Optional[str]) -> AffineMat:
    if not t_str or not t_str.strip():
        return IDENTITY_MAT
    cur = IDENTITY_MAT
    for m in _TRANSFORM_RE.finditer(t_str):
        fn = m.group(1).strip()
        vals = [float(nm.group(0)) for nm in _NUM_RE.finditer(m.group(2))]
        if fn == "translate" and vals:
            cur = _mul_affine(cur, (1.0, 0.0, 0.0, 1.0, vals[0], vals[1] if len(vals) > 1 else 0.0))
        elif fn == "scale" and vals:
            cur = _mul_affine(cur, (vals[0], 0.0, 0.0, vals[1] if len(vals) > 1 else vals[0], 0.0, 0.0))
        elif fn == "rotate" and vals:
            rad = math.radians(vals[0])
            ca, sa = math.cos(rad), math.sin(rad)
            rot = (ca, sa, -sa, ca, 0.0, 0.0)
            if len(vals) >= 3:
                cur = _mul_affine(cur, (1.0, 0.0, 0.0, 1.0, vals[1], vals[2]))
                cur = _mul_affine(cur, rot)
                cur = _mul_affine(cur, (1.0, 0.0, 0.0, 1.0, -vals[1], -vals[2]))
            else:
                cur = _mul_affine(cur, rot)
        elif fn == "skewX" and vals:
            cur = _mul_affine(cur, (1.0, 0.0, math.tan(math.radians(vals[0])), 1.0, 0.0, 0.0))
        elif fn == "skewY" and vals:
            cur = _mul_affine(cur, (1.0, math.tan(math.radians(vals[0])), 0.0, 1.0, 0.0, 0.0))
        elif fn == "matrix" and len(vals) >= 6:
            cur = _mul_affine(cur, (vals[0], vals[1], vals[2], vals[3], vals[4], vals[5]))
    return cur


def _parse_svg_dims_and_viewbox(root: ET.Element) -> Tuple[float, float, float, float, float, float]:
    """Resolve physical (w_mm, h_mm) and SVG user-space viewBox (vb_min_x, vb_min_y, vb_w, vb_h)."""
    m_vb = _VB_RE.match(root.attrib.get("viewBox", ""))
    vb = (float(m_vb.group(1)), float(m_vb.group(2)), float(m_vb.group(3)), float(m_vb.group(4))) if m_vb else None

    def _len_mm(raw: Optional[str]) -> Tuple[Optional[float], bool]:
        if not raw:
            return None, False
        m = _LEN_RE.match(raw)
        if not m:
            return None, False
        val = float(m.group(1))
        unit = (m.group(2) or "").lower()
        if unit == "mm":
            return val, True
        if unit == "cm":
            return val * 10.0, True
        if unit == "in":
            return val * 25.4, True
        if unit == "pt":
            return val * MM_PER_PT, True
        return val * MM_PER_PT, False

    w_val, w_explicit = _len_mm(root.attrib.get("width"))
    h_val, h_explicit = _len_mm(root.attrib.get("height"))
    if w_val is not None and (not math.isfinite(w_val) or w_val <= 0.0):
        raise ValueError(f"SVG width must be a finite positive length, got {root.attrib.get('width')!r}.")
    if h_val is not None and (not math.isfinite(h_val) or h_val <= 0.0):
        raise ValueError(f"SVG height must be a finite positive length, got {root.attrib.get('height')!r}.")
    if vb is not None:
        vb_x, vb_y, vb_w, vb_h = vb
        if not (math.isfinite(vb_x) and math.isfinite(vb_y) and math.isfinite(vb_w) and math.isfinite(vb_h)):
            raise ValueError(f"SVG viewBox must contain finite numbers, got {root.attrib.get('viewBox')!r}.")
        if vb_w <= 0.0 or vb_h <= 0.0:
            raise ValueError(f"SVG viewBox width/height must be positive, got {root.attrib.get('viewBox')!r}.")
        w_mm = w_val if (w_val and w_explicit) else (vb_w * MM_PER_PT)
        h_mm = h_val if (h_val and h_explicit) else (vb_h * MM_PER_PT)
    else:
        w_mm = w_val if (w_val and w_val > 0.0) else 127.0
        h_mm = h_val if (h_val and h_val > 0.0) else 177.8
        vb_x, vb_y, vb_w, vb_h = 0.0, 0.0, w_mm * PT_PER_MM, h_mm * PT_PER_MM
    if not (math.isfinite(w_mm) and math.isfinite(h_mm) and w_mm > 0.0 and h_mm > 0.0):
        raise ValueError(f"Resolved SVG dimensions must be finite positive mm, got ({w_mm!r}, {h_mm!r}).")
    return float(w_mm), float(h_mm), float(vb_x), float(vb_y), float(vb_w), float(vb_h)


def _read_num(d: str, pos: int) -> Optional[Tuple[float, int]]:
    m_ws = _WS_COMMA_RE.match(d, pos)
    if m_ws:
        pos = m_ws.end()
    m = _NUM_RE.match(d, pos)
    return (float(m.group(0)), m.end()) if m else None


def _read_flag(d: str, pos: int) -> Optional[Tuple[int, int]]:
    m_ws = _WS_COMMA_RE.match(d, pos)
    if m_ws:
        pos = m_ws.end()
    m = _FLAG_RE.match(d, pos)
    return (int(m.group(0)), m.end()) if m else None


def _arc_center_params(
    x0: float,
    y0: float,
    rx: float,
    ry: float,
    x_rot_deg: float,
    large_arc: int,
    sweep: int,
    x1: float,
    y1: float,
) -> Optional[Tuple[float, float, float, float, float, float, float, float]]:
    if x0 == x1 and y0 == y1:
        return None
    rx, ry = abs(rx), abs(ry)
    if rx < 1e-9 or ry < 1e-9:
        return None
    phi = math.radians(x_rot_deg % 360.0)
    cp, sp = math.cos(phi), math.sin(phi)
    dx2, dy2 = 0.5 * (x0 - x1), 0.5 * (y0 - y1)
    x1p = cp * dx2 + sp * dy2
    y1p = -sp * dx2 + cp * dy2
    lam = (x1p * x1p) / (rx * rx) + (y1p * y1p) / (ry * ry)
    if lam > 1.0:
        sl = math.sqrt(lam)
        rx *= sl
        ry *= sl
    rx2, ry2, x1p2, y1p2 = rx * rx, ry * ry, x1p * x1p, y1p * y1p
    coef = math.sqrt(max(0.0, rx2 * ry2 - rx2 * y1p2 - ry2 * x1p2) / max(1e-12, rx2 * y1p2 + ry2 * x1p2))
    if large_arc == sweep:
        coef = -coef
    cxp = coef * (rx * y1p / ry)
    cyp = coef * (-ry * x1p / rx)
    cx = cp * cxp - sp * cyp + 0.5 * (x0 + x1)
    cy = sp * cxp + cp * cyp + 0.5 * (y0 + y1)

    def _ang(ux: float, uy: float, vx: float, vy: float) -> float:
        dot_c = max(-1.0, min(1.0, (ux * vx + uy * vy) / max(1e-12, math.hypot(ux, uy) * math.hypot(vx, vy))))
        ang = math.acos(dot_c)
        return -ang if (ux * vy - uy * vx) < 0.0 else ang

    ux, uy = (x1p - cxp) / rx, (y1p - cyp) / ry
    vx, vy = (-x1p - cxp) / rx, (-y1p - cyp) / ry
    th1 = _ang(1.0, 0.0, ux, uy)
    dth = _ang(ux, uy, vx, vy)
    if sweep == 0 and dth > 0.0:
        dth -= 2.0 * math.pi
    elif sweep == 1 and dth < 0.0:
        dth += 2.0 * math.pi
    return cx, cy, rx, ry, cp, sp, th1, dth


def _sample_svg_path_mm(
    d: str,
    mat_to_mm: AffineMat,
    max_chord_mm: float = 0.30,
) -> List[Tuple[np.ndarray, bool]]:
    """Sample SVG path commands (M/L/H/V/C/S/Q/T/A/Z, absolute & relative) into millimeter polylines."""
    if not d:
        return []
    a, b, c, dm, e, f = mat_to_mm
    scale_approx = math.sqrt(max(1e-9, 0.5 * (a * a + b * b + c * c + dm * dm)))
    step_mm = max(0.12, float(max_chord_mm))

    def _xf(px: float, py: float) -> Tuple[float, float]:
        return (a * px + c * py + e, b * px + dm * py + f)

    out: List[Tuple[np.ndarray, bool]] = []
    cur: List[Tuple[float, float]] = []
    cx = cy = sx = sy = 0.0
    lc2x = lc2y = lqx = lqy = 0.0
    cmd = prev_cmd = ""
    pos, n_len = 0, len(d)

    while pos < n_len:
        m_ws = _WS_COMMA_RE.match(d, pos)
        if m_ws:
            pos = m_ws.end()
            if pos >= n_len:
                break
        m_cmd = _CMD_RE.match(d, pos)
        if m_cmd:
            cmd = m_cmd.group(0)
            pos = m_cmd.end()
            if cmd in ("Z", "z"):
                if cur:
                    out.append((np.asarray(cur, dtype=np.float64), True))
                    cur = []
                cx, cy = sx, sy
                prev_cmd, cmd = cmd, ""
            continue
        if not cmd:
            pos += 1
            continue

        if cmd in ("M", "m"):
            r0 = _read_num(d, pos)
            r1 = _read_num(d, r0[1]) if r0 else None
            if not r1:
                break
            nx, ny = (r0[0], r1[0]) if cmd == "M" else (cx + r0[0], cy + r1[0])
            pos = r1[1]
            if cur:
                out.append((np.asarray(cur, dtype=np.float64), False))
            cx = sx = nx
            cy = sy = ny
            cur = [_xf(cx, cy)]
            prev_cmd = cmd
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            r0 = _read_num(d, pos)
            r1 = _read_num(d, r0[1]) if r0 else None
            if not r1:
                break
            if not cur:
                cur.append(_xf(cx, cy))
            cx, cy = (r0[0], r1[0]) if cmd == "L" else (cx + r0[0], cy + r1[0])
            pos = r1[1]
            cur.append(_xf(cx, cy))
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            r0 = _read_num(d, pos)
            if not r0:
                break
            if not cur:
                cur.append(_xf(cx, cy))
            cx = r0[0] if cmd == "H" else cx + r0[0]
            pos = r0[1]
            cur.append(_xf(cx, cy))
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            r0 = _read_num(d, pos)
            if not r0:
                break
            if not cur:
                cur.append(_xf(cx, cy))
            cy = r0[0] if cmd == "V" else cy + r0[0]
            pos = r0[1]
            cur.append(_xf(cx, cy))
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            vals: List[float] = []
            p_cur = pos
            for _ in range(6):
                r_num = _read_num(d, p_cur)
                if not r_num:
                    vals = []
                    break
                vals.append(r_num[0])
                p_cur = r_num[1]
            if not vals:
                break
            pos = p_cur
            if not cur:
                cur.append(_xf(cx, cy))
            x1, y1, x2, y2, nx, ny = vals
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                nx += cx
                ny += cy
            ctrl_mm = (
                math.hypot(x1 - cx, y1 - cy)
                + math.hypot(x2 - x1, y2 - y1)
                + math.hypot(nx - x2, ny - y2)
            ) * scale_approx
            n_st = max(4, min(64, int(math.ceil(ctrl_mm / step_mm))))
            for k in range(1, n_st + 1):
                t = k / float(n_st)
                u = 1.0 - t
                cur.append(
                    _xf(
                        u * u * u * cx + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * nx,
                        u * u * u * cy + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * ny,
                    )
                )
            lc2x, lc2y, cx, cy, prev_cmd = x2, y2, nx, ny, cmd
        elif cmd in ("S", "s"):
            vals = []
            p_cur = pos
            for _ in range(4):
                r_num = _read_num(d, p_cur)
                if not r_num:
                    vals = []
                    break
                vals.append(r_num[0])
                p_cur = r_num[1]
            if not vals:
                break
            pos = p_cur
            if not cur:
                cur.append(_xf(cx, cy))
            x2, y2, nx, ny = vals
            if cmd == "s":
                x2 += cx
                y2 += cy
                nx += cx
                ny += cy
            x1, y1 = (2.0 * cx - lc2x, 2.0 * cy - lc2y) if prev_cmd in ("C", "c", "S", "s") else (cx, cy)
            ctrl_mm = (
                math.hypot(x1 - cx, y1 - cy)
                + math.hypot(x2 - x1, y2 - y1)
                + math.hypot(nx - x2, ny - y2)
            ) * scale_approx
            n_st = max(4, min(64, int(math.ceil(ctrl_mm / step_mm))))
            for k in range(1, n_st + 1):
                t = k / float(n_st)
                u = 1.0 - t
                cur.append(
                    _xf(
                        u * u * u * cx + 3.0 * u * u * t * x1 + 3.0 * u * t * t * x2 + t * t * t * nx,
                        u * u * u * cy + 3.0 * u * u * t * y1 + 3.0 * u * t * t * y2 + t * t * t * ny,
                    )
                )
            lc2x, lc2y, cx, cy, prev_cmd = x2, y2, nx, ny, cmd
        elif cmd in ("Q", "q"):
            vals = []
            p_cur = pos
            for _ in range(4):
                r_num = _read_num(d, p_cur)
                if not r_num:
                    vals = []
                    break
                vals.append(r_num[0])
                p_cur = r_num[1]
            if not vals:
                break
            pos = p_cur
            if not cur:
                cur.append(_xf(cx, cy))
            qx, qy, nx, ny = vals
            if cmd == "q":
                qx += cx
                qy += cy
                nx += cx
                ny += cy
            ctrl_mm = (math.hypot(qx - cx, qy - cy) + math.hypot(nx - qx, ny - qy)) * scale_approx
            n_st = max(3, min(48, int(math.ceil(ctrl_mm / step_mm))))
            for k in range(1, n_st + 1):
                t = k / float(n_st)
                u = 1.0 - t
                cur.append(_xf(u * u * cx + 2.0 * u * t * qx + t * t * nx, u * u * cy + 2.0 * u * t * qy + t * t * ny))
            lqx, lqy, cx, cy, prev_cmd = qx, qy, nx, ny, cmd
        elif cmd in ("T", "t"):
            r0 = _read_num(d, pos)
            r1 = _read_num(d, r0[1]) if r0 else None
            if not r1:
                break
            pos = r1[1]
            if not cur:
                cur.append(_xf(cx, cy))
            nx, ny = (r0[0], r1[0]) if cmd == "T" else (cx + r0[0], cy + r1[0])
            qx, qy = (2.0 * cx - lqx, 2.0 * cy - lqy) if prev_cmd in ("Q", "q", "T", "t") else (cx, cy)
            ctrl_mm = (math.hypot(qx - cx, qy - cy) + math.hypot(nx - qx, ny - qy)) * scale_approx
            n_st = max(3, min(48, int(math.ceil(ctrl_mm / step_mm))))
            for k in range(1, n_st + 1):
                t = k / float(n_st)
                u = 1.0 - t
                cur.append(_xf(u * u * cx + 2.0 * u * t * qx + t * t * nx, u * u * cy + 2.0 * u * t * qy + t * t * ny))
            lqx, lqy, cx, cy, prev_cmd = qx, qy, nx, ny, cmd
        elif cmd in ("A", "a"):
            r_rx = _read_num(d, pos)
            r_ry = _read_num(d, r_rx[1]) if r_rx else None
            r_rot = _read_num(d, r_ry[1]) if r_ry else None
            r_fa = _read_flag(d, r_rot[1]) if r_rot else None
            r_fs = _read_flag(d, r_fa[1]) if r_fa else None
            r_x = _read_num(d, r_fs[1]) if r_fs else None
            r_y = _read_num(d, r_x[1]) if r_x else None
            if not r_y:
                break
            pos = r_y[1]
            if not cur:
                cur.append(_xf(cx, cy))
            nx, ny = (r_x[0], r_y[0]) if cmd == "A" else (cx + r_x[0], cy + r_y[0])
            params = _arc_center_params(cx, cy, r_rx[0], r_ry[0], r_rot[0], r_fa[0], r_fs[0], nx, ny)
            if params is None:
                cur.append(_xf(nx, ny))
            else:
                acx, acy, arx, ary, cp, sp, th1, dth = params
                arc_mm = max(arx, ary) * abs(dth) * scale_approx
                n_st = max(4, min(96, int(math.ceil(arc_mm / step_mm))))
                for k in range(1, n_st + 1):
                    if k == n_st:
                        cur.append(_xf(nx, ny))
                    else:
                        t = th1 + dth * (k / float(n_st))
                        ct, st = math.cos(t), math.sin(t)
                        cur.append(_xf(acx + cp * arx * ct - sp * ary * st, acy + sp * arx * ct + cp * ary * st))
            cx, cy, prev_cmd = nx, ny, cmd
        else:
            pos += 1
    if cur:
        out.append((np.asarray(cur, dtype=np.float64), False))
    return out


def _shape_to_path_d(el: ET.Element) -> str:
    tag = _local_tag(el)
    if tag == "path":
        return el.attrib.get("d", "")
    if tag == "rect":
        x = float(el.attrib.get("x", 0) or 0)
        y = float(el.attrib.get("y", 0) or 0)
        w = float(el.attrib.get("width", 0) or 0)
        h = float(el.attrib.get("height", 0) or 0)
        if w <= 0.0 or h <= 0.0:
            return ""
        rx = min(0.5 * w, max(0.0, float(el.attrib.get("rx", el.attrib.get("ry", 0)) or 0)))
        ry = min(0.5 * h, max(0.0, float(el.attrib.get("ry", el.attrib.get("rx", 0)) or 0)))
        if rx <= 1e-6 or ry <= 1e-6:
            return f"M {x} {y} L {x + w} {y} L {x + w} {y + h} L {x} {y + h} Z"
        return (
            f"M {x + rx} {y} L {x + w - rx} {y} A {rx} {ry} 0 0 1 {x + w} {y + ry} "
            f"L {x + w} {y + h - ry} A {rx} {ry} 0 0 1 {x + w - rx} {y + h} "
            f"L {x + rx} {y + h} A {rx} {ry} 0 0 1 {x} {y + h - ry} "
            f"L {x} {y + ry} A {rx} {ry} 0 0 1 {x + rx} {y} Z"
        )
    if tag in ("circle", "ellipse"):
        cx = float(el.attrib.get("cx", 0) or 0)
        cy = float(el.attrib.get("cy", 0) or 0)
        rx = float(el.attrib.get("r" if tag == "circle" else "rx", 0) or 0)
        ry = float(el.attrib.get("r" if tag == "circle" else "ry", 0) or 0)
        if rx <= 0.0 or ry <= 0.0:
            return ""
        return (
            f"M {cx + rx} {cy} A {rx} {ry} 0 1 0 {cx - rx} {cy} "
            f"A {rx} {ry} 0 1 0 {cx + rx} {cy} Z"
        )
    if tag == "polygon":
        nums = [float(m.group(0)) for m in _NUM_RE.finditer(el.attrib.get("points", ""))]
        if len(nums) < 6:
            return ""
        pts = " L ".join(f"{nums[i]} {nums[i + 1]}" for i in range(0, len(nums) - 1, 2))
        return f"M {pts} Z"
    return ""


def _extract_cut_layers(root: ET.Element, user_to_mm: AffineMat) -> List[Dict[str, Any]]:
    """Extract ordered cut layers while recursing into *_PenGroup containers and skipping Draw/Pen subtrees."""
    layers: List[Dict[str, Any]] = []

    def _is_draw_node(el: ET.Element) -> bool:
        eid = (el.attrib.get("id") or "").strip()
        op = (el.attrib.get("data-operation") or "").strip().lower()
        cout = _cricut_attr(el, "layerOutputType").lower()
        return (
            op == "draw"
            or cout == "draw"
            or (("_Pen_" in eid or eid.endswith("_Pen")) and not eid.endswith("_PenGroup"))
        )

    def _norm_fill(raw: str) -> str:
        s = (raw or "").strip()
        if not s:
            return ""
        if s.lower() in ("none", "transparent"):
            return "none"
        m6 = _HEX6_SEARCH_RE.search(s)
        if m6:
            return "#" + m6.group(1).upper()
        m3 = _HEX3_SEARCH_RE.search(s)
        if m3:
            h3 = m3.group(1).upper()
            return "#" + "".join(ch * 2 for ch in h3)
        return s

    def _collect_direct_cut_shapes(
        parent: ET.Element,
        cur_mat: AffineMat,
        inh_fill: str,
    ) -> Tuple[List[Tuple[str, AffineMat]], str]:
        shapes: List[Tuple[str, AffineMat]] = []
        first_fill = ""
        for ch in parent:
            tag = _local_tag(ch)
            if tag not in _SHAPE_TAGS or _is_draw_node(ch):
                continue
            st = _parse_style(ch)
            if _is_hidden(ch, st):
                continue
            eff_fill = _norm_fill(
                st.get("fill")
                or ch.attrib.get("fill")
                or _cricut_attr(ch, "layerFillColorOriginal")
                or inh_fill
                or "#000000"
            )
            if eff_fill == "none":
                continue
            d_str = _shape_to_path_d(ch)
            if d_str:
                s_mat = _mul_affine(cur_mat, _parse_transform(ch.attrib.get("transform")))
                shapes.append((d_str, s_mat))
                if not first_fill and eff_fill.startswith("#"):
                    first_fill = eff_fill
        resolved = first_fill or (inh_fill if inh_fill.startswith("#") else "#1B2A4A")
        return shapes, resolved

    def _walk(parent: ET.Element, parent_mat: AffineMat, inh_fill: str) -> None:
        for ch in parent:
            tag = _local_tag(ch)
            if tag in _SKIP_TAGS or tag in _SHAPE_TAGS:
                continue
            st = _parse_style(ch)
            if _is_hidden(ch, st) or _is_draw_node(ch):
                continue
            g_mat = _mul_affine(parent_mat, _parse_transform(ch.attrib.get("transform")))
            g_fill = _norm_fill(st.get("fill") or ch.attrib.get("fill") or inh_fill)
            if tag == "g":
                gid = (ch.attrib.get("id") or "").strip()
                if gid.endswith("_PenGroup"):
                    _walk(ch, g_mat, g_fill)
                    continue
                direct_shapes, resolved_fill = _collect_direct_cut_shapes(ch, g_mat, g_fill)
                if direct_shapes:
                    layers.append({
                        "layer_id": gid or f"L{len(layers):02d}_Cut",
                        "fill_hex": resolved_fill,
                        "shapes": direct_shapes,
                    })
                if any(_local_tag(sub) in ("g", "svg") for sub in ch):
                    _walk(ch, g_mat, g_fill)
            elif tag == "svg":
                _walk(ch, g_mat, g_fill)

    root_st = _parse_style(root)
    if not _is_hidden(root, root_st):
        root_mat = _mul_affine(user_to_mm, _parse_transform(root.attrib.get("transform")))
        root_fill = _norm_fill(root_st.get("fill") or root.attrib.get("fill") or "")
        _walk(root, root_mat, root_fill)
        bare_shapes, bare_fill = _collect_direct_cut_shapes(root, root_mat, root_fill)
        if bare_shapes:
            layers.append({
                "layer_id": (root.attrib.get("id") or "").strip() or "L00_Root",
                "fill_hex": bare_fill,
                "shapes": bare_shapes,
            })
    return layers


_K2_U8 = np.ones((2, 2), dtype=np.uint8)
_K3_U8 = np.ones((3, 3), dtype=np.uint8)
_K4_U8 = np.ones((4, 4), dtype=np.uint8)


def _refine_local_ball_caliper(
    mask_u8: np.ndarray,
    dist_px: np.ndarray,
    xc_full: int,
    yc_full: int,
    ppm: float,
    take_max: bool = False,
    search_radius: int = 3,
    require_distinct_voids: bool = False,
    full_void_cc: Optional[np.ndarray] = None,
) -> Tuple[float, float, float]:
    """Measure exact sub-pixel antipodal chord width inside a bounded local Euclidean ball patch."""
    ch, cw = mask_u8.shape
    xc = max(0, min(cw - 1, int(xc_full)))
    yc = max(0, min(ch - 1, int(yc_full)))
    rs = max(3, int(search_radius))
    ys0, ys1 = max(0, yc - rs), min(ch, yc + rs + 1)
    xs0, xs1 = max(0, xc - rs), min(cw, xc + rs + 1)
    win_d = dist_px[ys0:ys1, xs0:xs1]
    max_d = float(win_d.max()) if win_d.size > 0 else 0.0
    if max_d <= 0.0:
        return 0.0, float(xc), float(yc)
    if (2.0 * max_d) / ppm > 16.0:
        ry, rx = np.unravel_index(int(np.argmax(win_d)), win_d.shape)
        return float(max(0.5, 2.0 * max_d - 0.5) / ppm), float(xs0 + rx), float(ys0 + ry)

    margin = int(math.ceil(max_d)) + rs + 4
    py0, py1 = max(0, yc - margin), min(ch, yc + margin + 1)
    px0, px1 = max(0, xc - margin), min(cw, xc + margin + 1)
    patch = mask_u8[py0:py1, px0:px1]
    ph, pw = patch.shape
    zy, zx = np.nonzero(patch == 0)
    if len(zy) == 0:
        return float(max(0.5, 2.0 * max_d - 0.5) / ppm), float(xc), float(yc)

    p_dist, p_lbl = cv2.distanceTransformWithLabels(patch, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    max_lbl = int(p_lbl.max())
    zero_y = np.zeros(max_lbl + 1, dtype=np.float32)
    zero_x = np.zeros(max_lbl + 1, dtype=np.float32)
    lbl_z = p_lbl[zy, zx]
    zero_y[lbl_z] = zy.astype(np.float32)
    zero_x[lbl_z] = zx.astype(np.float32)

    near_by = zero_y[p_lbl]
    near_bx = zero_x[p_lbl]
    near_vid: Optional[np.ndarray] = None
    if require_distinct_voids:
        if full_void_cc is not None:
            void_sub = full_void_cc[py0:py1, px0:px1]
            near_vid = void_sub[near_by.astype(np.int32), near_bx.astype(np.int32)]
        else:
            n_vcc, void_cc = cv2.connectedComponents((patch == 0).astype(np.uint8), connectivity=4)
            if n_vcc > 2:
                near_vid = void_cc[near_by.astype(np.int32), near_bx.astype(np.int32)]
    yg, xg = np.indices((ph, pw), dtype=np.float32)
    inv_d = np.where(p_dist > 0.0, 1.0 / np.maximum(p_dist, 1e-6), 0.0)
    nx_p = (near_bx - xg) * inv_d
    ny_p = (near_by - yg) * inv_d

    min_chord = np.full((ph, pw), np.inf, dtype=np.float32)
    p_bool = patch > 0
    step_floor = max(2.2, min(3.8, 0.55 * float(ppm)))
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        s_y0, s_y1 = slice(0, ph - dy), slice(dy, ph)
        s_x0 = slice(0, pw - dx) if dx >= 0 else slice(-dx, pw)
        s_x1 = slice(dx, pw) if dx >= 0 else slice(0, pw + dx)
        both = p_bool[s_y0, s_x0] & p_bool[s_y1, s_x1]
        dot = nx_p[s_y0, s_x0] * nx_p[s_y1, s_x1] + ny_p[s_y0, s_x0] * ny_p[s_y1, s_x1]
        opp = both & (dot <= -0.5)
        if near_vid is not None:
            v_a = near_vid[s_y0, s_x0]
            v_b = near_vid[s_y1, s_x1]
            opp = opp & (v_a > 0) & (v_b > 0) & (v_a != v_b)
        if opp.any():
            bx_a, by_a = near_bx[s_y0, s_x0], near_by[s_y0, s_x0]
            bx_b, by_b = near_bx[s_y1, s_x1], near_by[s_y1, s_x1]
            cdx = bx_b - bx_a
            cdy = by_b - by_a
            clen = np.hypot(cdx, cdy)
            if not take_max and near_vid is None:
                # Reject convex triangle/peninsula tips touching a single void: along perpendicular bridge axis (+/-v),
                # a true bridge stays inside cardstock beyond the apex depth (>= 0.80 * clen) on BOTH sides.
                inv_c = 1.0 / np.maximum(clen, 1e-6)
                vx = -cdy * inv_c
                vy = cdx * inv_c
                mx_c = 0.5 * (bx_a + bx_b)
                my_c = 0.5 * (by_a + by_b)
                st_p = np.maximum(step_floor, 0.80 * clen)
                px_pos = np.rint(mx_c + st_p * vx).astype(np.int32)
                py_pos = np.rint(my_c + st_p * vy).astype(np.int32)
                px_neg = np.rint(mx_c - st_p * vx).astype(np.int32)
                py_neg = np.rint(my_c - st_p * vy).astype(np.int32)
                pos_in = (
                    (px_pos < 0) | (px_pos >= pw) | (py_pos < 0) | (py_pos >= ph)
                    | p_bool[np.clip(py_pos, 0, ph - 1), np.clip(px_pos, 0, pw - 1)]
                )
                neg_in = (
                    (px_neg < 0) | (px_neg >= pw) | (py_neg < 0) | (py_neg >= ph)
                    | p_bool[np.clip(py_neg, 0, ph - 1), np.clip(px_neg, 0, pw - 1)]
                )
                opp = opp & pos_in & neg_in
            if opp.any():
                ch_px = np.maximum(0.5, clen - 1.0)
                min_chord[s_y0, s_x0] = np.where(opp, np.minimum(min_chord[s_y0, s_x0], ch_px), min_chord[s_y0, s_x0])
                min_chord[s_y1, s_x1] = np.where(opp, np.minimum(min_chord[s_y1, s_x1], ch_px), min_chord[s_y1, s_x1])

    wy0, wy1 = ys0 - py0, ys1 - py0
    wx0, wx1 = xs0 - px0, xs1 - px0
    win_chord = min_chord[wy0:wy1, wx0:wx1]
    has_opp = np.isfinite(win_chord)
    if has_opp.any():
        if take_max:
            ry, rx = np.unravel_index(int(np.argmax(np.where(has_opp, win_chord, -1.0))), win_chord.shape)
        else:
            ry, rx = np.unravel_index(int(np.argmin(np.where(has_opp, win_chord, np.inf))), win_chord.shape)
        return float(win_chord[ry, rx]) / float(ppm), float(xs0 + rx), float(ys0 + ry)

    if require_distinct_voids:
        return 999.0, float(xc), float(yc)
    ry, rx = np.unravel_index(int(np.argmax(win_d)), win_d.shape)
    return float(max(0.5, 2.0 * float(win_d[ry, rx]) - 0.5)) / float(ppm), float(xs0 + rx), float(ys0 + ry)


def _clip_polygon_to_box_px(pts: np.ndarray, xmin: float, ymin: float, xmax: float, ymax: float) -> np.ndarray:
    """Clip a 2D polygon against an axis-aligned bounding box (Sutherland-Hodgman) to prevent int32 overflow."""
    poly = [(float(p[0]), float(p[1])) for p in pts]
    for axis, bound, is_min in ((0, xmin, True), (0, xmax, False), (1, ymin, True), (1, ymax, False)):
        if not poly:
            break
        nxt: List[Tuple[float, float]] = []
        prev = poly[-1]
        prev_in = (prev[axis] >= bound) if is_min else (prev[axis] <= bound)
        for cur in poly:
            cur_in = (cur[axis] >= bound) if is_min else (cur[axis] <= bound)
            if cur_in != prev_in:
                denom = cur[axis] - prev[axis]
                t = (bound - prev[axis]) / denom if abs(denom) > 1e-12 else 0.0
                ix = prev[0] + t * (cur[0] - prev[0])
                iy = prev[1] + t * (cur[1] - prev[1])
                nxt.append((bound, iy) if axis == 0 else (ix, bound))
            if cur_in:
                nxt.append(cur)
            prev, prev_in = cur, cur_in
        poly = nxt
    if len(poly) < 3:
        return np.empty((0, 2), dtype=np.float64)
    return np.asarray(poly, dtype=np.float64)


def _measure_layer_physics(
    shapes: List[Tuple[str, AffineMat]],
    layer_id: str,
    w_mm: float,
    h_mm: float,
    target_min_neck_mm: float,
    ppm: float = 6.25,
) -> Dict[str, Any]:
    """Rasterize one cut layer at full resolution and compute CCs, confetti, and two-scale local-ball neck widths."""
    max_side_mm = max(w_mm, h_mm, 1e-6)
    if max_side_mm * ppm > 2048.0:
        ppm = max(0.25, 2048.0 / max_side_mm)
    pad = 6
    w_vb_px = max(8, int(round(w_mm * ppm)))
    h_vb_px = max(8, int(round(h_mm * ppm)))
    w_full = w_vb_px + 2 * pad
    h_full = h_vb_px + 2 * pad
    p2 = ppm * ppm
    clip_lim_x = float(w_full + 64)
    clip_lim_y = float(h_full + 64)

    path_ring_groups: List[Tuple[List[np.ndarray], int, int, int, int]] = []
    small_vec_rings: List[Tuple[float, float, float, int, int, int, int]] = []
    open_subpaths = 0
    lx0, ly0, lx1, ly1 = w_full, h_full, 0, 0

    for d_str, mat in shapes:
        rings_2x: List[np.ndarray] = []
        px0, py0, px1, py1 = w_full, h_full, 0, 0
        for pts_mm, closed in _sample_svg_path_mm(d_str, mat, max_chord_mm=0.35):
            if len(pts_mm) < 2 or not np.isfinite(pts_mm).all():
                continue
            gap_mm = float(math.hypot(pts_mm[-1, 0] - pts_mm[0, 0], pts_mm[-1, 1] - pts_mm[0, 1]))
            if (not closed) and gap_mm > 0.10:
                open_subpaths += 1
                continue
            if len(pts_mm) < 3:
                continue
            s_area_mm2 = 0.5 * abs(
                float(np.sum(pts_mm[:, 0] * np.roll(pts_mm[:, 1], -1) - np.roll(pts_mm[:, 0], -1) * pts_mm[:, 1]))
            )
            if not math.isfinite(s_area_mm2) or s_area_mm2 <= 1e-6:
                continue
            pts_px = pts_mm * ppm + float(pad)
            if (
                float(pts_px[:, 0].min()) < -64.0
                or float(pts_px[:, 1].min()) < -64.0
                or float(pts_px[:, 0].max()) > clip_lim_x
                or float(pts_px[:, 1].max()) > clip_lim_y
            ):
                pts_px = _clip_polygon_to_box_px(pts_px, -64.0, -64.0, clip_lim_x, clip_lim_y)
                if len(pts_px) < 3:
                    continue
            x0 = max(pad, int(math.floor(float(pts_px[:, 0].min()))) - 1)
            y0 = max(pad, int(math.floor(float(pts_px[:, 1].min()))) - 1)
            x1 = min(w_full - pad, int(math.ceil(float(pts_px[:, 0].max()))) + 1)
            y1 = min(h_full - pad, int(math.ceil(float(pts_px[:, 1].max()))) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            rings_2x.append(np.rint(pts_px * 16.0).astype(np.int32))
            px0, py0, px1, py1 = min(px0, x0), min(py0, y0), max(px1, x1), max(py1, y1)
            if s_area_mm2 < 2.0:
                small_vec_rings.append((
                    s_area_mm2,
                    float(pts_mm[:, 0].mean()),
                    float(pts_mm[:, 1].mean()),
                    x0,
                    y0,
                    x1,
                    y1,
                ))
        if rings_2x and px0 < px1 and py0 < py1:
            path_ring_groups.append((rings_2x, px0, py0, px1, py1))
            lx0, ly0, lx1, ly1 = min(lx0, px0), min(ly0, py0), max(lx1, px1), max(ly1, py1)

    is_text = bool(
        _EXPLICIT_TEXT_ID_RE.search(layer_id)
        or (_TEXT_LAYER_ID_RE.search(layer_id) and not _STRUCT_SINGLE_ID_RE.search(layer_id))
    )
    is_explicit_text = bool(_EXPLICIT_TEXT_ID_RE.search(layer_id))

    if not path_ring_groups or lx0 >= lx1 or ly0 >= ly1:
        n_crumbs = len(small_vec_rings)
        return {
            "layer_id": layer_id,
            "is_text_or_applique": is_text,
            "area_mm2": 0.0,
            "piece_count": 0,
            "confetti_count": n_crumbs,
            "micro_shard_count": 0,
            "total_component_count": n_crumbs,
            "open_cut_subpaths": open_subpaths,
            "min_neck_mm": 0.0,
            "target_min_neck_mm": round(float(target_min_neck_mm), 2),
            "neck_pass": False,
            "hotspots": [],
            "hotspot_details": [],
            "single_piece_verified": False,
            "zero_confetti_verified": n_crumbs == 0,
            "status": "FAIL",
        }

    cx0 = max(0, lx0 - pad)
    cy0 = max(0, ly0 - pad)
    cx1 = min(w_full, lx1 + pad)
    cy1 = min(h_full, ly1 + pad)
    if (cy1 - cy0) % 2 == 1:
        if cy1 < h_full:
            cy1 += 1
        elif cy0 > 0:
            cy0 -= 1
    if (cx1 - cx0) % 2 == 1:
        if cx1 < w_full:
            cx1 += 1
        elif cx0 > 0:
            cx0 -= 1
    ch, cw = cy1 - cy0, cx1 - cx0
    mask_u8 = np.zeros((ch, cw), dtype=np.uint8)

    if len(path_ring_groups) == 1:
        rings_s4, _, _, _, _ = path_ring_groups[0]
        off_s4 = np.array([16 * cx0, 16 * cy0], dtype=np.int32)
        cv2.fillPoly(mask_u8, [ring - off_s4 for ring in rings_s4], 1, shift=4)
    else:
        for rings_s4, px0, py0, px1, py1 in path_ring_groups:
            bw, bh = px1 - px0, py1 - py0
            buf_1x = np.zeros((bh, bw), dtype=np.uint8)
            off_s4 = np.array([16 * px0, 16 * py0], dtype=np.int32)
            cv2.fillPoly(buf_1x, [ring - off_s4 for ring in rings_s4], 1, shift=4)
            mask_u8[py0 - cy0:py1 - cy0, px0 - cx0:px1 - cx0] |= buf_1x

    return _measure_cropped_raster_physics(
        mask_u8=mask_u8,
        cx0=cx0,
        cy0=cy0,
        pad=pad,
        w_vb_px=w_vb_px,
        h_vb_px=h_vb_px,
        w_mm=w_mm,
        h_mm=h_mm,
        ppm=ppm,
        layer_id=layer_id,
        is_text=is_text,
        is_explicit_text=is_explicit_text,
        target_min_neck_mm=target_min_neck_mm,
        open_subpaths=open_subpaths,
        small_vec_rings=small_vec_rings,
    )


def _fill_corner_registration_pinholes(
    mask_u8: np.ndarray,
    *,
    cx0: int,
    cy0: int,
    pad: int,
    w_vb_px: int,
    h_vb_px: int,
    w_mm: float,
    h_mm: float,
    ppm: float,
) -> np.ndarray:
    """Exempt standard 1.8 mm corner alignment pinholes near the 4 sheet corners from structural neck audits."""
    if w_mm < 25.0 or h_mm < 25.0 or ppm <= 0.0:
        return mask_u8
    inv_u8 = (mask_u8 == 0).astype(np.uint8)
    n_bg, bg_cc, bg_st, bg_cent = cv2.connectedComponentsWithStats(inv_u8, connectivity=4)
    if n_bg <= 2:
        return mask_u8
    p2 = ppm * ppm
    min_a = max(0.80, float(VM_PINHOLE_MIN_AREA_MM2) * 0.55)
    max_a = max(5.20, float(VM_PINHOLE_MAX_AREA_MM2) * 1.40)
    corner_lim = float(VM_PINHOLE_CORNER_DIST_MM) + 1.0
    ch, cw = mask_u8.shape
    fill_ids: List[int] = []
    corners_mm = ((0.0, 0.0), (w_mm, 0.0), (0.0, h_mm), (w_mm, h_mm))
    for vid in range(1, n_bg):
        x0_v = int(bg_st[vid, cv2.CC_STAT_LEFT])
        y0_v = int(bg_st[vid, cv2.CC_STAT_TOP])
        w_v = int(bg_st[vid, cv2.CC_STAT_WIDTH])
        h_v = int(bg_st[vid, cv2.CC_STAT_HEIGHT])
        # Interior holes only (never touch exterior background)
        if x0_v <= 0 or y0_v <= 0 or (x0_v + w_v) >= cw or (y0_v + h_v) >= ch:
            continue
        a_mm2 = float(bg_st[vid, cv2.CC_STAT_AREA]) / p2
        if not (min_a <= a_mm2 <= max_a):
            continue
        aspect = float(max(w_v, h_v)) / float(max(1, min(w_v, h_v)))
        if aspect > 1.75:
            continue
        hx_mm = ((cx0 + float(bg_cent[vid, 0]) + 0.5 - pad) / float(max(1, w_vb_px))) * w_mm
        hy_mm = ((cy0 + float(bg_cent[vid, 1]) + 0.5 - pad) / float(max(1, h_vb_px))) * h_mm
        if any(math.hypot(hx_mm - kx, hy_mm - ky) <= corner_lim for kx, ky in corners_mm):
            fill_ids.append(vid)
    if not fill_ids:
        return mask_u8
    out = mask_u8.copy()
    for vid in fill_ids:
        out[bg_cc == vid] = 1
    return out


def _measure_cropped_raster_physics(
    *,
    mask_u8: np.ndarray,
    cx0: int,
    cy0: int,
    pad: int,
    w_vb_px: int,
    h_vb_px: int,
    w_mm: float,
    h_mm: float,
    ppm: float,
    layer_id: str,
    is_text: bool,
    target_min_neck_mm: float,
    is_explicit_text: bool = False,
    open_subpaths: int = 0,
    small_vec_rings: Sequence[Tuple[float, float, float, int, int, int, int]] = (),
) -> Dict[str, Any]:
    """Evaluate connected components, confetti, and morphological Tsuri bridge necks on a binary raster patch."""
    ch, cw = mask_u8.shape
    p2 = ppm * ppm

    def _to_1000(x_crop: float, y_crop: float) -> List[int]:
        u = (cx0 + x_crop + 0.5 - pad) / float(max(1, w_vb_px))
        v = (cy0 + y_crop + 0.5 - pad) / float(max(1, h_vb_px))
        return [
            int(max(0, min(1000, round(u * 1000.0)))),
            int(max(0, min(1000, round(v * 1000.0)))),
        ]

    subpixel_confetti = 0
    confetti_hotspots: List[Tuple[float, List[int]]] = []
    for s_area, cx_mm, cy_mm, rx0, ry0, rx1, ry1 in small_vec_rings:
        roi = mask_u8[max(0, ry0 - cy0):min(ch, ry1 - cy0), max(0, rx0 - cx0):min(cw, rx1 - cx0)]
        if not roi.any():
            subpixel_confetti += 1
            confetti_hotspots.append((
                max(0.05, math.sqrt(s_area)),
                [
                    int(max(0, min(1000, round(cx_mm / max(w_mm, 1e-6) * 1000.0)))),
                    int(max(0, min(1000, round(cy_mm / max(h_mm, 1e-6) * 1000.0)))),
                ],
            ))

    # Full-resolution connected components + SIMD distance transform
    n_cc, cc_map, cc_stats, cc_cent = cv2.connectedComponentsWithStats(mask_u8, connectivity=8)
    dist_px = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    piece_count = 0
    confetti_count = subpixel_confetti
    micro_shard_count = 0
    bad_text_dots = 0
    fg_px_total = 0

    neck_candidates: List[Tuple[float, float, float, str]] = []
    piece_peaks: List[Tuple[float, int, int]] = []
    for cid in range(1, n_cc):
        area_px = int(cc_stats[cid, cv2.CC_STAT_AREA])
        fg_px_total += area_px
        a_mm2 = float(area_px) / p2
        x0_c = int(cc_stats[cid, cv2.CC_STAT_LEFT])
        y0_c = int(cc_stats[cid, cv2.CC_STAT_TOP])
        w_c = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        h_c = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        if n_cc == 2:
            _, max_val_d, _, max_loc = cv2.minMaxLoc(dist_px[y0_c:y0_c + h_c, x0_c:x0_c + w_c])
            peak_d = float(max_val_d)
            peak_x, peak_y = x0_c + int(max_loc[0]), y0_c + int(max_loc[1])
        else:
            sub_m = cc_map[y0_c:y0_c + h_c, x0_c:x0_c + w_c] == cid
            sub_d = dist_px[y0_c:y0_c + h_c, x0_c:x0_c + w_c]
            masked_d = np.where(sub_m, sub_d, -1.0)
            flat_idx = int(np.argmax(masked_d))
            ry_max, rx_max = divmod(flat_idx, w_c)
            peak_d = float(sub_d[ry_max, rx_max])
            peak_x, peak_y = x0_c + int(rx_max), y0_c + int(ry_max)

        approx_w_mm = float(max(0.1, 2.0 * peak_d - 0.5)) / float(ppm)
        if a_mm2 < 2.0:
            if is_text and a_mm2 >= float(PUNCTUATION_MIN_DOT_AREA_MM2):
                c_max_w_mm, _, _ = _refine_local_ball_caliper(mask_u8, dist_px, peak_x, peak_y, ppm, take_max=True)
                if c_max_w_mm >= 1.15:
                    micro_shard_count += 1
                    continue
            else:
                c_max_w_mm = approx_w_mm
            confetti_count += 1
            confetti_hotspots.append((c_max_w_mm, _to_1000(float(cc_cent[cid, 0]), float(cc_cent[cid, 1]))))
        elif a_mm2 < 4.0:
            micro_shard_count += 1
            c_max_w_mm, _, _ = _refine_local_ball_caliper(mask_u8, dist_px, peak_x, peak_y, ppm, take_max=True)
            if is_text and c_max_w_mm < 1.00:
                bad_text_dots += 1
            if not is_text:
                confetti_hotspots.append((c_max_w_mm, _to_1000(float(cc_cent[cid, 0]), float(cc_cent[cid, 1]))))
        else:
            piece_count += 1
            piece_peaks.append((approx_w_mm, peak_x, peak_y))

    if piece_peaks:
        piece_peaks.sort(key=lambda item: item[0])
        for idx_p, (approx_w, px_k, py_k) in enumerate(piece_peaks[:8]):
            c_max_w_mm, ex_x, ex_y = _refine_local_ball_caliper(mask_u8, dist_px, px_k, py_k, ppm, take_max=True)
            neck_candidates.append((c_max_w_mm, ex_x, ex_y, "thin_component"))

    total_cc = (n_cc - 1) + subpixel_confetti
    total_area_mm2 = round(float(fg_px_total) / p2, 2)
    eff_target_mm = min(float(target_min_neck_mm), 1.05) if is_explicit_text else float(target_min_neck_mm)

    struct_u8 = (
        _fill_corner_registration_pinholes(
            mask_u8,
            cx0=cx0,
            cy0=cy0,
            pad=pad,
            w_vb_px=w_vb_px,
            h_vb_px=h_vb_px,
            w_mm=w_mm,
            h_mm=h_mm,
            ppm=ppm,
        )
        if total_area_mm2 >= 25.0
        else mask_u8
    )
    struct_dist_px = (
        cv2.distanceTransform(struct_u8, cv2.DIST_L2, 5)
        if struct_u8 is not mask_u8
        else dist_px
    )
    if struct_u8 is not mask_u8 and piece_count == 1:
        # Refresh single-piece thin_component peak using pinhole-exempted mask
        _, max_sd, _, max_sloc = cv2.minMaxLoc(struct_dist_px)
        c_max_s, ex_xs, ex_ys = _refine_local_ball_caliper(
            struct_u8, struct_dist_px, int(max_sloc[0]), int(max_sloc[1]), ppm, take_max=True
        )
        neck_candidates = [(c_max_s, ex_xs, ex_ys, "thin_component")]

    # L2-cached SIMD max-pooled grid preserves every 1-px bridge while accelerating global topology
    pool_k = 4 if max(ch, cw) >= 720 else 3
    pool_off = pool_k // 2
    k_pool = _K4_U8 if pool_k == 4 else _K3_U8
    h2 = (ch + pool_k - 1) // pool_k
    w2 = (cw + pool_k - 1) // pool_k
    if h2 >= 4 and w2 >= 4 and fg_px_total > 0:
        ph_pad = h2 * pool_k - ch
        pw_pad = w2 * pool_k - cw
        d_padded = np.pad(struct_dist_px, ((0, ph_pad), (0, pw_pad)), mode="constant") if (ph_pad or pw_pad) else struct_dist_px
        d2 = cv2.dilate(d_padded, k_pool, anchor=(0, 0))[0::pool_k, 0::pool_k]
        m2 = (d2 > 0.0).astype(np.uint8)
        m2_bool = m2 > 0
        ppm2 = float(ppm) / float(pool_k)
        p2_coarse = ppm2 * ppm2
        w2_approx_mm = np.where(m2_bool, np.maximum(0.1, (2.0 * d2 - 0.8) / ppm), 0.0).astype(np.float32)

        fg2_y, fg2_x = np.nonzero(m2)
        air2_border = cv2.dilate(m2, _K3_U8) > m2
        z2_y, z2_x = np.nonzero(air2_border)
        _, dt2_lbl = cv2.distanceTransformWithLabels(m2, cv2.DIST_L2, 3, labelType=cv2.DIST_LABEL_PIXEL)
        max_lbl2 = int(dt2_lbl[fg2_y, fg2_x].max()) if len(fg2_y) > 0 else 0
        lbl2_z = dt2_lbl[z2_y, z2_x]
        v_z = lbl2_z <= max_lbl2
        if not v_z.all():
            z2_y, z2_x, lbl2_z = z2_y[v_z], z2_x[v_z], lbl2_z[v_z]

        # M2: Dual Void-Seam Walls on L2 grid -> exact full-res local-ball caliper refinement
        n_bg2, bg_cc2, bg_stats2, _ = cv2.connectedComponentsWithStats(1 - m2, connectivity=4)
        ext_id2 = int(bg_cc2[0, 0])
        min_void2_px = max(2, int(round(0.25 * p2_coarse)))
        sig_lut2 = np.zeros(n_bg2, dtype=np.int32)
        sig_lut2[ext_id2] = ext_id2
        n_sig2 = 1
        for vid in range(1, n_bg2):
            if vid != ext_id2 and int(bg_stats2[vid, cv2.CC_STAT_AREA]) >= min_void2_px:
                sig_lut2[vid] = vid
                n_sig2 += 1

        if n_sig2 >= 2 and len(fg2_y) > 0:
            _, full_void_cc = cv2.connectedComponents((struct_u8 == 0).astype(np.uint8), connectivity=4)
            dt2_to_void = np.zeros(max_lbl2 + 1, dtype=np.int32)
            dt2_to_void[lbl2_z] = sig_lut2[bg_cc2[z2_y, z2_x]]
            near_void2 = np.zeros((h2, w2), dtype=np.int32)
            near_void2[fg2_y, fg2_x] = dt2_to_void[dt2_lbl[fg2_y, fg2_x]]

            ww_l: List[np.ndarray] = []
            wx_l: List[np.ndarray] = []
            wy_l: List[np.ndarray] = []
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                ys0, ys1 = slice(0, h2 - dy), slice(dy, h2)
                xs0 = slice(0, w2 - dx) if dx >= 0 else slice(-dx, w2)
                xs1 = slice(dx, w2) if dx >= 0 else slice(0, w2 + dx)
                v0, v1 = near_void2[ys0, xs0], near_void2[ys1, xs1]
                hy, hx = np.nonzero((v0 > 0) & (v1 > 0) & (v0 != v1))
                if len(hy) > 0:
                    ya = hy
                    xa = hx + (0 if dx >= 0 else -dx)
                    yb = hy + dy
                    xb = xa + dx
                    ww_l.append(np.minimum(w2_approx_mm[ya, xa], w2_approx_mm[yb, xb]))
                    wx_l.append(xa)
                    wy_l.append(ya)
            if ww_l:
                all_ww = np.concatenate(ww_l)
                all_wx = np.concatenate(wx_l)
                all_wy = np.concatenate(wy_l)
                cell2 = max(4, int(round(8.0 * ppm2)))
                gcols = int(w2 // cell2) + 2
                cids = (all_wy // cell2).astype(np.int64) * gcols + (all_wx // cell2).astype(np.int64)
                ord_w = np.argsort(all_ww)
                _, u_pos = np.unique(cids[ord_w], return_index=True)
                for p_i in np.sort(u_pos)[:5]:
                    iw = int(ord_w[p_i])
                    ex_w, ex_x, ex_y = _refine_local_ball_caliper(
                        struct_u8,
                        struct_dist_px,
                        pool_k * int(all_wx[iw]) + pool_off,
                        pool_k * int(all_wy[iw]) + pool_off,
                        ppm,
                        search_radius=pool_k,
                        require_distinct_voids=True,
                        full_void_cc=full_void_cc,
                    )
                    if ex_w < 900.0:
                        neck_candidates.append((ex_w, ex_x, ex_y, "void_wall"))

        # M1: 2D SIMD Steepest-Ascent Basin Persistence on L2 grid -> exact full-res caliper
        if len(fg2_y) > 0:
            d2_pad = np.pad(d2, 1, mode="constant", constant_values=0.0)
            m2_pad = np.pad(m2_bool, 1, mode="constant", constant_values=False)
            id_pad = np.full((h2 + 2, w2 + 2), -1, dtype=np.int32)
            flat_ids = np.arange(h2 * w2, dtype=np.int32).reshape(h2, w2)
            id_pad[1 : h2 + 1, 1 : w2 + 1] = flat_ids

            bs2_g = np.zeros((h2, w2), dtype=np.float32)
            pa2_g = flat_ids.copy()
            for dy, dx, inv_s in (
                (-1, 0, 1.0),
                (1, 0, 1.0),
                (0, -1, 1.0),
                (0, 1, 1.0),
                (-1, -1, 0.70710678),
                (-1, 1, 0.70710678),
                (1, -1, 0.70710678),
                (1, 1, 0.70710678),
            ):
                ys = slice(1 + dy, h2 + 1 + dy)
                xs = slice(1 + dx, w2 + 1 + dx)
                vn = m2_bool & m2_pad[ys, xs]
                sl2 = (d2_pad[ys, xs] - d2) * inv_s
                bet = vn & (sl2 > bs2_g + 1e-5)
                np.copyto(bs2_g, sl2, where=bet)
                np.copyto(pa2_g, id_pad[ys, xs], where=bet)

            sink2 = (m2_bool & (pa2_g == flat_ids)).astype(np.uint8)
            pa2_flat = pa2_g.ravel()
            for _ in range(max(1, int(math.ceil(math.log2(h2 + w2 + 2))))):
                pa2_flat = pa2_flat[pa2_flat]

            sink2_br = (cv2.dilate(sink2, _K3_U8) > 0) & m2_bool
            nb_p1, s_cc2 = cv2.connectedComponents(sink2_br.astype(np.uint8), connectivity=8)
            if nb_p1 > 2:
                b2_grid = np.where(m2_bool, s_cc2.ravel()[pa2_flat].reshape(h2, w2), 0)
                b2_fg = b2_grid[fg2_y, fg2_x]
                w2_fg = w2_approx_mm[fg2_y, fg2_x]
                b_cnt = np.bincount(b2_fg, minlength=nb_p1)
                b_area = b_cnt.astype(np.float64) / p2_coarse
                b_sx = np.bincount(b2_fg, weights=fg2_x.astype(np.float64), minlength=nb_p1)
                b_sy = np.bincount(b2_fg, weights=fg2_y.astype(np.float64), minlength=nb_p1)

                b_peak = np.zeros(nb_p1, dtype=np.float64)
                ord_b = np.argsort(b2_fg)
                bs_arr = b2_fg[ord_b]
                ws_arr = w2_fg[ord_b]
                starts = np.r_[0, np.flatnonzero(bs_arr[1:] != bs_arr[:-1]) + 1]
                b_peak[bs_arr[starts]] = np.maximum.reduceat(ws_arr, starts)

                lo_l: List[np.ndarray] = []
                hi_l: List[np.ndarray] = []
                we_l: List[np.ndarray] = []
                ex_l: List[np.ndarray] = []
                ey_l: List[np.ndarray] = []
                for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                    ys0, ys1 = slice(0, h2 - dy), slice(dy, h2)
                    xs0 = slice(0, w2 - dx) if dx >= 0 else slice(-dx, w2)
                    xs1 = slice(dx, w2) if dx >= 0 else slice(0, w2 + dx)
                    ba_s, bb_s = b2_grid[ys0, xs0], b2_grid[ys1, xs1]
                    hy, hx = np.nonzero((ba_s > 0) & (bb_s > 0) & (ba_s != bb_s))
                    if len(hy) == 0:
                        continue
                    ya = hy
                    xa = hx + (0 if dx >= 0 else -dx)
                    yb = hy + dy
                    xb = xa + dx
                    ua, vb = b2_grid[ya, xa], b2_grid[yb, xb]
                    wa, wb = w2_approx_mm[ya, xa], w2_approx_mm[yb, xb]
                    pa_m = wa <= wb
                    lo_l.append(np.minimum(ua, vb))
                    hi_l.append(np.maximum(ua, vb))
                    we_l.append(np.minimum(wa, wb))
                    ex_l.append(np.where(pa_m, xa, xb))
                    ey_l.append(np.where(pa_m, ya, yb))

                if we_l:
                    a_lo = np.concatenate(lo_l).astype(np.int64)
                    a_hi = np.concatenate(hi_l).astype(np.int64)
                    a_we = np.concatenate(we_l)
                    a_ex = np.concatenate(ex_l)
                    a_ey = np.concatenate(ey_l)
                    pkeys = a_lo * int(nb_p1) + a_hi
                    ord_d = np.argsort(-a_we)
                    _, u_ep = np.unique(pkeys[ord_d], return_index=True)
                    best_ep = ord_d[np.sort(u_ep)]

                    uf_p = list(range(nb_p1))
                    uf_a = b_area.copy()
                    uf_pk = b_peak.copy()

                    def _find2(x_i: int) -> int:
                        while uf_p[x_i] != x_i:
                            uf_p[x_i] = uf_p[uf_p[x_i]]
                            x_i = uf_p[x_i]
                        return x_i

                    min_prom = max(0.35, 2.0 / ppm)
                    saddle_raw: List[Tuple[float, float, float]] = []
                    for ei in best_ep:
                        u0, v0 = int(a_lo[ei]), int(a_hi[ei])
                        w_sad = float(a_we[ei])
                        sx2, sy2 = float(a_ex[ei]), float(a_ey[ei])
                        ru, rv = _find2(u0), _find2(v0)
                        if ru == rv:
                            continue
                        if (
                            uf_a[ru] >= 3.0
                            and uf_a[rv] >= 3.0
                            and (uf_pk[ru] - w_sad) >= min_prom
                            and (uf_pk[rv] - w_sad) >= min_prom
                        ):
                            if b_peak[u0] <= w_sad + 0.25 and b_cnt[u0] > 0 and b_area[u0] <= 250.0:
                                sx2 = float(b_sx[u0] / b_cnt[u0])
                                sy2 = float(b_sy[u0] / b_cnt[u0])
                            elif b_peak[v0] <= w_sad + 0.25 and b_cnt[v0] > 0 and b_area[v0] <= 250.0:
                                sx2 = float(b_sx[v0] / b_cnt[v0])
                                sy2 = float(b_sy[v0] / b_cnt[v0])
                            saddle_raw.append((w_sad, sx2, sy2))
                        uf_p[rv] = ru
                        uf_a[ru] += uf_a[rv]
                        if uf_pk[rv] > uf_pk[ru]:
                            uf_pk[ru] = uf_pk[rv]

                    if saddle_raw:
                        saddle_raw.sort(key=lambda item: item[0])
                        cell_s = max(4.0, 8.0 * ppm2)
                        seen_s_cells: set[Tuple[int, int]] = set()
                        refined_s = 0
                        for _ws, sx2, sy2 in saddle_raw:
                            sc_key = (int(sx2 // cell_s), int(sy2 // cell_s))
                            if sc_key in seen_s_cells:
                                continue
                            seen_s_cells.add(sc_key)
                            ex_w, ex_x, ex_y = _refine_local_ball_caliper(
                                struct_u8,
                                struct_dist_px,
                                int(round(pool_k * sx2 + pool_off)),
                                int(round(pool_k * sy2 + pool_off)),
                                ppm,
                                search_radius=pool_k,
                            )
                            neck_candidates.append((ex_w, ex_x, ex_y, "bridge_saddle"))
                            refined_s += 1
                            if refined_s >= 6:
                                break

        # M4: Long Cantilever Peninsula Strip on L2 grid -> exact full-res caliper
        has_enough_thin_necks = sum(1 for w_c, _, _, k_c in neck_candidates if k_c != "thin_component" and w_c <= 2.5) >= 3
        if len(fg2_y) > 0 and len(z2_y) > 0 and not has_enough_thin_necks:
            z2_by = np.zeros(max_lbl2 + 1, dtype=np.float32)
            z2_bx = np.zeros(max_lbl2 + 1, dtype=np.float32)
            z2_by[lbl2_z] = z2_y.astype(np.float32)
            z2_bx[lbl2_z] = z2_x.astype(np.float32)
            nx2_g = np.zeros((h2, w2), dtype=np.float32)
            ny2_g = np.zeros((h2, w2), dtype=np.float32)
            fl2 = dt2_lbl[fg2_y, fg2_x]
            dx_z = z2_bx[fl2] - fg2_x.astype(np.float32)
            dy_z = z2_by[fl2] - fg2_y.astype(np.float32)
            inv_len = 1.0 / np.maximum(np.hypot(dx_z, dy_z), 1e-6)
            nx2_g[fg2_y, fg2_x] = dx_z * inv_len
            ny2_g[fg2_y, fg2_x] = dy_z * inv_len

            anti2 = np.zeros((h2, w2), dtype=bool)
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                ys0, ys1 = slice(0, h2 - dy), slice(dy, h2)
                xs0 = slice(0, w2 - dx) if dx >= 0 else slice(-dx, w2)
                xs1 = slice(dx, w2) if dx >= 0 else slice(0, w2 + dx)
                hit_a = (
                    m2_bool[ys0, xs0]
                    & m2_bool[ys1, xs1]
                    & ((nx2_g[ys0, xs0] * nx2_g[ys1, xs1] + ny2_g[ys0, xs0] * ny2_g[ys1, xs1]) <= -0.88)
                )
                anti2[ys0, xs0] |= hit_a
                anti2[ys1, xs1] |= hit_a

            thin_a2 = anti2 & (w2_approx_mm <= 4.0)
            if thin_a2.any():
                tgrp2 = (cv2.dilate(thin_a2.astype(np.uint8), _K3_U8) > 0) & m2_bool & (w2_approx_mm <= 4.4)
                ntg, tg_cc2, tg_st2, _ = cv2.connectedComponentsWithStats(tgrp2.astype(np.uint8), connectivity=8)
                pen_raw: List[Tuple[float, int, int]] = []
                for tid in range(1, ntg):
                    if int(tg_st2[tid, cv2.CC_STAT_AREA]) < max(3, int(round(1.5 * ppm2))):
                        continue
                    xt, yt = int(tg_st2[tid, cv2.CC_STAT_LEFT]), int(tg_st2[tid, cv2.CC_STAT_TOP])
                    wt, ht = int(tg_st2[tid, cv2.CC_STAT_WIDTH]), int(tg_st2[tid, cv2.CC_STAT_HEIGHT])
                    pm = (tg_cc2[yt:yt + ht, xt:xt + wt] == tid) & thin_a2[yt:yt + ht, xt:xt + wt]
                    if not pm.any():
                        continue
                    ry_t, rx_t = np.nonzero(pm)
                    span_mm = math.hypot(float(rx_t.max() - rx_t.min()), float(ry_t.max() - ry_t.min())) / float(ppm2)
                    wv = w2_approx_mm[yt:yt + ht, xt:xt + wt][pm]
                    w_med = float(np.median(wv))
                    if span_mm >= max(3.5, 2.5 * w_med):
                        mk = int(np.argmin(np.abs(wv - w_med)))
                        pen_raw.append((w_med, pool_k * (xt + int(rx_t[mk])) + pool_off, pool_k * (yt + int(ry_t[mk])) + pool_off))
                if pen_raw:
                    pen_raw.sort(key=lambda item: item[0])
                    for _wm, px_m, py_m in pen_raw[:5]:
                        ex_w, ex_x, ex_y = _refine_local_ball_caliper(struct_u8, struct_dist_px, px_m, py_m, ppm, search_radius=pool_k)
                        neck_candidates.append((ex_w, ex_x, ex_y, "peninsula_strip"))

    if neck_candidates:
        neck_candidates.sort(key=lambda item: item[0])
        min_neck_mm = round(float(neck_candidates[0][0]), 2)
    else:
        min_neck_mm = round(float(max(0.0, 2.0 * float(struct_dist_px.max()) - 0.5) / ppm), 2) if fg_px_total > 0 else 0.0

    # Top-3 [x_1000, y_1000] hotspots per layer (real structural bridges/rails <= 12 mm + confetti shards)
    nms_px = max(8.0, 0.06 * math.hypot(w_mm, h_mm)) * ppm
    chosen_xy: List[Tuple[float, float]] = []
    hotspots_1000: List[List[int]] = []
    hotspot_details: List[Dict[str, Any]] = []
    hotspot_ceiling_mm = max(12.0, float(target_min_neck_mm) * 4.0)

    for w_cand, xc, yc, kind in neck_candidates:
        if w_cand > hotspot_ceiling_mm:
            break
        if any(math.hypot(xc - ox, yc - oy) < nms_px for ox, oy in chosen_xy):
            continue
        chosen_xy.append((xc, yc))
        pt_1000 = _to_1000(xc, yc)
        w_round = round(float(w_cand), 2)
        sev = (
            "CRITICAL"
            if w_round < eff_target_mm
            else ("CAUTION" if w_round < eff_target_mm * 1.25 else "SAFE")
        )
        hotspots_1000.append(pt_1000)
        hotspot_details.append({
            "x_1000": pt_1000[0],
            "y_1000": pt_1000[1],
            "pt_1000": pt_1000,
            "neck_mm": w_round,
            "kind": kind,
            "severity": sev,
        })
        if len(hotspots_1000) >= 3:
            break

    if len(hotspots_1000) < 3 and confetti_hotspots:
        confetti_hotspots.sort(key=lambda item: item[0])
        for w_cf, pt_1000 in confetti_hotspots:
            if pt_1000 not in hotspots_1000:
                hotspots_1000.append(pt_1000)
                hotspot_details.append({
                    "x_1000": pt_1000[0],
                    "y_1000": pt_1000[1],
                    "pt_1000": pt_1000,
                    "neck_mm": round(float(w_cf), 2),
                    "kind": "confetti",
                    "severity": "CRITICAL",
                })
                if len(hotspots_1000) >= 3:
                    break

    if is_text:
        zero_confetti_ok = confetti_count == 0 and bad_text_dots == 0
        single_piece_ok = piece_count >= 1 and zero_confetti_ok and open_subpaths == 0
    else:
        zero_confetti_ok = confetti_count == 0 and micro_shard_count == 0
        single_piece_ok = total_cc == 1 and piece_count == 1 and open_subpaths == 0

    neck_pass = min_neck_mm >= eff_target_mm
    if (not zero_confetti_ok) or (not single_piece_ok) or (not neck_pass):
        status = "FAIL"
    elif min_neck_mm < eff_target_mm * 1.25:
        status = "WARN"
    else:
        status = "PASS"

    return {
        "layer_id": layer_id,
        "is_text_or_applique": is_text,
        "is_explicit_text": bool(is_explicit_text),
        "area_mm2": total_area_mm2,
        "piece_count": int(piece_count),
        "confetti_count": int(confetti_count),
        "micro_shard_count": int(micro_shard_count),
        "total_component_count": int(total_cc),
        "open_cut_subpaths": int(open_subpaths),
        "min_neck_mm": min_neck_mm,
        "target_min_neck_mm": round(eff_target_mm, 2),
        "neck_pass": bool(neck_pass),
        "hotspots": hotspots_1000,
        "hotspot_details": hotspot_details,
        "single_piece_verified": bool(single_piece_ok),
        "zero_confetti_verified": bool(zero_confetti_ok),
        "status": status,
    }


def analyze_svg_tsuri_bridge_heatmap(
    svg_text: str,
    target_min_neck_mm: float = 1.0,
) -> Dict[str, Any]:
    """Audit all cut layers of a 1:1 Joy Xtra SVG for Tsuri bridge neck stress, piece unity, and zero confetti."""
    t0 = time.perf_counter()
    if isinstance(target_min_neck_mm, bool):
        raise ValueError("target_min_neck_mm must be a finite positive number.")
    if target_min_neck_mm is None:
        raw_target = float(VM_PEEL_NECK_FAIL_MM)
    else:
        try:
            raw_target = float(target_min_neck_mm)
        except (TypeError, ValueError) as exc:
            raise ValueError("target_min_neck_mm must be a finite positive number.") from exc
    if not math.isfinite(raw_target) or raw_target <= 0.0:
        raise ValueError(f"target_min_neck_mm must be finite and > 0, got {target_min_neck_mm!r}.")
    target_mm = max(0.1, raw_target)
    if svg_text is not None and not isinstance(svg_text, str):
        raise ValueError(f"svg_text must be a string, got {type(svg_text).__name__}.")
    cleaned = (svg_text or "").strip()
    if not cleaned:
        return {
            "overall_min_neck_mm": 0.0,
            "target_min_neck_mm": round(target_mm, 2),
            "zero_confetti_verified": False,
            "single_piece_verified": False,
            "anti_scam_verdict": "NEEDS_REINFORCEMENT",
            "total_confetti_count": 0,
            "total_piece_count": 0,
            "layer_count": 0,
            "w_mm": 0.0,
            "h_mm": 0.0,
            "ppm": 7.5,
            "elapsed_ms": 0.0,
            "layers": [],
        }

    root = ET.fromstring(cleaned)
    w_mm, h_mm, vb_x, vb_y, vb_w, vb_h = _parse_svg_dims_and_viewbox(root)
    sx_mm = w_mm / vb_w
    sy_mm = h_mm / vb_h
    user_to_mm: AffineMat = (sx_mm, 0.0, 0.0, sy_mm, -vb_x * sx_mm, -vb_y * sy_mm)

    raw_layers = _extract_cut_layers(root, user_to_mm)
    total_area_budget = len(raw_layers) * w_mm * h_mm
    if total_area_budget >= 320_000.0:
        eff_ppm = 5.0
    elif len(raw_layers) >= 10:
        eff_ppm = 6.0
    else:
        eff_ppm = 6.25

    layer_reports: List[Dict[str, Any]] = []
    for idx, entry in enumerate(raw_layers):
        rep = _measure_layer_physics(
            entry["shapes"],
            entry["layer_id"],
            w_mm,
            h_mm,
            target_min_neck_mm=target_mm,
            ppm=eff_ppm,
        )
        rep["layer_index"] = idx
        rep["layer_idx"] = idx
        rep["fill_hex"] = entry["fill_hex"]
        layer_reports.append(rep)

    non_empty_necks = [r["min_neck_mm"] for r in layer_reports if r["area_mm2"] > 0.0]
    struct_necks = [
        r["min_neck_mm"]
        for r in layer_reports
        if r["area_mm2"] > 0.0 and not bool(r.get("is_explicit_text"))
    ]
    all_necks_pass = all(bool(r.get("neck_pass", False)) for r in layer_reports if r["area_mm2"] > 0.0)
    eff_necks_for_min = struct_necks if (struct_necks and all_necks_pass) else non_empty_necks
    overall_min_neck = round(float(min(eff_necks_for_min)), 2) if eff_necks_for_min else 0.0
    total_confetti = sum(int(r["confetti_count"]) for r in layer_reports)
    total_pieces = sum(int(r["piece_count"]) for r in layer_reports)
    has_layers = len(layer_reports) > 0 and len(non_empty_necks) == len(layer_reports)
    all_zero_confetti = has_layers and all(bool(r["zero_confetti_verified"]) for r in layer_reports)
    all_single_piece = has_layers and all(bool(r["single_piece_verified"]) for r in layer_reports)
    verdict = (
        "CERTIFIED_PHYSICAL_STRATA"
        if (has_layers and all_zero_confetti and all_single_piece and all_necks_pass and overall_min_neck >= round(target_mm, 2))
        else "NEEDS_REINFORCEMENT"
    )

    return {
        "overall_min_neck_mm": overall_min_neck,
        "target_min_neck_mm": round(target_mm, 2),
        "zero_confetti_verified": bool(all_zero_confetti),
        "single_piece_verified": bool(all_single_piece),
        "anti_scam_verdict": verdict,
        "total_confetti_count": int(total_confetti),
        "total_piece_count": int(total_pieces),
        "layer_count": len(layer_reports),
        "w_mm": round(w_mm, 4),
        "h_mm": round(h_mm, 4),
        "ppm": eff_ppm,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "layers": layer_reports,
    }


def analyze_masks_tsuri_bridge_heatmap(
    masks: Sequence[Any],
    w_mm: float = 127.0,
    h_mm: float = 177.8,
    target_min_neck_mm: float = 1.0,
    *,
    layer_ids: Optional[Sequence[str]] = None,
    fill_hexes: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Audit an ordered stack of 2D boolean/binary cardstock masks for Tsuri bridge stress, piece unity, and confetti."""
    t0 = time.perf_counter()
    if isinstance(w_mm, bool) or isinstance(h_mm, bool):
        raise ValueError("w_mm and h_mm must be finite positive numbers.")
    try:
        fw_mm = float(w_mm)
        fh_mm = float(h_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError("w_mm and h_mm must be finite positive numbers.") from exc
    if not (math.isfinite(fw_mm) and math.isfinite(fh_mm) and fw_mm > 0.0 and fh_mm > 0.0):
        raise ValueError(f"w_mm and h_mm must be finite positive numbers, got ({w_mm!r}, {h_mm!r}).")

    if isinstance(target_min_neck_mm, bool):
        raise ValueError("target_min_neck_mm must be a finite positive number.")
    try:
        raw_target = float(VM_PEEL_NECK_FAIL_MM if target_min_neck_mm is None else target_min_neck_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError("target_min_neck_mm must be a finite positive number.") from exc
    if not math.isfinite(raw_target) or raw_target <= 0.0:
        raise ValueError(f"target_min_neck_mm must be finite and > 0, got {target_min_neck_mm!r}.")
    target_mm = max(0.1, raw_target)

    if not isinstance(masks, (list, tuple)):
        raise ValueError("masks must be a sequence of 2D arrays.")
    if not masks:
        return {
            "overall_min_neck_mm": 0.0,
            "target_min_neck_mm": round(target_mm, 2),
            "zero_confetti_verified": False,
            "single_piece_verified": False,
            "anti_scam_verdict": "NEEDS_REINFORCEMENT",
            "total_confetti_count": 0,
            "total_piece_count": 0,
            "layer_count": 0,
            "w_mm": round(fw_mm, 4),
            "h_mm": round(fh_mm, 4),
            "ppm": 5.0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "layers": [],
        }

    expected_shape: Optional[Tuple[int, int]] = None
    bool_masks: List[np.ndarray] = []
    for idx, m in enumerate(masks):
        arr = np.asarray(m)
        if arr.ndim != 2 or arr.shape[0] <= 0 or arr.shape[1] <= 0:
            raise ValueError(f"Mask at index {idx} must be a non-empty 2D array, got shape {arr.shape!r}.")
        cur_shape = (int(arr.shape[0]), int(arr.shape[1]))
        if expected_shape is None:
            expected_shape = cur_shape
        elif cur_shape != expected_shape:
            raise ValueError(
                f"Mismatched mask shape at layer {idx}: expected {expected_shape}, got {cur_shape}."
            )
        if np.issubdtype(arr.dtype, np.floating):
            bool_masks.append(np.isfinite(arr) & (arr > 0))
        else:
            bool_masks.append(arr > 0)

    assert expected_shape is not None
    mh_in, mw_in = expected_shape
    # Resample non-isotropic or oversized rasters onto an isotropic millimeter grid for exact Euclidean distanceTransform
    target_ppm = 5.0 if (len(bool_masks) * fw_mm * fh_mm >= 320_000.0) else min(6.25, max(4.0, 0.5 * (mw_in / fw_mm + mh_in / fh_mm)))
    if max(fw_mm, fh_mm) * target_ppm > 1600.0:
        target_ppm = max(0.5, 1600.0 / max(fw_mm, fh_mm))
    iso_w = max(8, int(round(fw_mm * target_ppm)))
    iso_h = max(8, int(round(fh_mm * target_ppm)))
    ppm_x = mw_in / fw_mm
    ppm_y = mh_in / fh_mm
    need_resample = abs(ppm_x - ppm_y) / max(ppm_x, ppm_y, 1e-6) > 0.04 or max(mw_in, mh_in) > 1600
    eff_ppm = target_ppm if need_resample else 0.5 * (ppm_x + ppm_y)

    pad = 4
    layer_reports: List[Dict[str, Any]] = []
    for idx, bm in enumerate(bool_masks):
        lid = str(layer_ids[idx]) if (layer_ids and idx < len(layer_ids)) else f"L{idx:02d}_Cut"
        fhex = str(fill_hexes[idx]) if (fill_hexes and idx < len(fill_hexes)) else "#1B2A4A"
        is_text = bool(
            _EXPLICIT_TEXT_ID_RE.search(lid)
            or (_TEXT_LAYER_ID_RE.search(lid) and not _STRUCT_SINGLE_ID_RE.search(lid))
        )
        if need_resample:
            src_u8 = bm.astype(np.uint8)
            work_u8 = cv2.resize(src_u8, (iso_w, iso_h), interpolation=cv2.INTER_NEAREST)
            vb_w_px, vb_h_px = iso_w, iso_h
        else:
            work_u8 = bm.astype(np.uint8)
            vb_w_px, vb_h_px = mw_in, mh_in

        row_hits = np.flatnonzero(work_u8.any(axis=1))
        if row_hits.size == 0:
            rep: Dict[str, Any] = {
                "layer_id": lid,
                "is_text_or_applique": is_text,
                "area_mm2": 0.0,
                "piece_count": 0,
                "confetti_count": 0,
                "micro_shard_count": 0,
                "total_component_count": 0,
                "open_cut_subpaths": 0,
                "min_neck_mm": 0.0,
                "target_min_neck_mm": round(target_mm, 2),
                "neck_pass": False,
                "hotspots": [],
                "hotspot_details": [],
                "single_piece_verified": False,
                "zero_confetti_verified": True,
                "status": "FAIL",
            }
        else:
            col_hits = np.flatnonzero(work_u8.any(axis=0))
            y0 = max(0, int(row_hits[0]) - 2)
            y1 = min(vb_h_px, int(row_hits[-1]) + 3)
            x0 = max(0, int(col_hits[0]) - 2)
            x1 = min(vb_w_px, int(col_hits[-1]) + 3)
            crop_padded = np.pad(work_u8[y0:y1, x0:x1], pad, mode="constant", constant_values=0)
            rep = _measure_cropped_raster_physics(
                mask_u8=crop_padded,
                cx0=x0,
                cy0=y0,
                pad=pad,
                w_vb_px=vb_w_px,
                h_vb_px=vb_h_px,
                w_mm=fw_mm,
                h_mm=fh_mm,
                ppm=eff_ppm,
                layer_id=lid,
                is_text=is_text,
                target_min_neck_mm=target_mm,
            )
        rep["layer_index"] = idx
        rep["layer_idx"] = idx
        rep["fill_hex"] = fhex
        layer_reports.append(rep)

    non_empty_necks = [r["min_neck_mm"] for r in layer_reports if r["area_mm2"] > 0.0]
    struct_necks = [
        r["min_neck_mm"]
        for r in layer_reports
        if r["area_mm2"] > 0.0 and not bool(r.get("is_explicit_text"))
    ]
    all_necks_pass = all(bool(r.get("neck_pass", False)) for r in layer_reports if r["area_mm2"] > 0.0)
    eff_necks_for_min = struct_necks if (struct_necks and all_necks_pass) else non_empty_necks
    overall_min_neck = round(float(min(eff_necks_for_min)), 2) if eff_necks_for_min else 0.0
    total_confetti = sum(int(r["confetti_count"]) for r in layer_reports)
    total_pieces = sum(int(r["piece_count"]) for r in layer_reports)
    has_layers = len(layer_reports) > 0 and len(non_empty_necks) == len(layer_reports)
    all_zero_confetti = has_layers and all(bool(r["zero_confetti_verified"]) for r in layer_reports)
    all_single_piece = has_layers and all(bool(r["single_piece_verified"]) for r in layer_reports)
    verdict = (
        "CERTIFIED_PHYSICAL_STRATA"
        if (has_layers and all_zero_confetti and all_single_piece and all_necks_pass and overall_min_neck >= round(target_mm, 2))
        else "NEEDS_REINFORCEMENT"
    )
    return {
        "overall_min_neck_mm": overall_min_neck,
        "target_min_neck_mm": round(target_mm, 2),
        "zero_confetti_verified": bool(all_zero_confetti),
        "single_piece_verified": bool(all_single_piece),
        "anti_scam_verdict": verdict,
        "total_confetti_count": int(total_confetti),
        "total_piece_count": int(total_pieces),
        "layer_count": len(layer_reports),
        "w_mm": round(fw_mm, 4),
        "h_mm": round(fh_mm, 4),
        "ppm": round(float(eff_ppm), 4),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "layers": layer_reports,
    }


def _jig_arm_span_mm(card_dim_mm: float) -> float:
    """Interpolate L-bracket registration arm span dynamically across [115.0, 145.0] mm."""
    t = (max(60.0, float(card_dim_mm)) - 101.6) / 101.6
    return round(min(145.0, max(115.0, 115.0 + 30.0 * t)), 1)


def _arc_cubics_mm(
    cx: float,
    cy: float,
    radius: float,
    a0: float,
    a1: float,
) -> List[Tuple[float, float, float, float, float, float]]:
    """Approximate circular arc [a0 -> a1] using <= 90-degree C1 cubic Bezier segments in mm."""
    n_seg = max(1, int(math.ceil(abs(a1 - a0) / (0.5 * math.pi) - 1e-9)))
    segs: List[Tuple[float, float, float, float, float, float]] = []
    for k in range(n_seg):
        t0 = a0 + (a1 - a0) * (k / float(n_seg))
        t1 = a0 + (a1 - a0) * ((k + 1) / float(n_seg))
        alpha = (4.0 / 3.0) * math.tan(0.25 * (t1 - t0))
        x0 = cx + radius * math.cos(t0)
        y0 = cy + radius * math.sin(t0)
        x3 = cx + radius * math.cos(t1)
        y3 = cy + radius * math.sin(t1)
        x1 = x0 - alpha * radius * math.sin(t0)
        y1 = y0 + alpha * radius * math.cos(t0)
        x2 = x3 + alpha * radius * math.sin(t1)
        y2 = y3 - alpha * radius * math.cos(t1)
        segs.append((x1, y1, x2, y2, x3, y3))
    return segs


def _fmt_pt(val_mm: float, max_mm: float, max_pt_str: str) -> str:
    if abs(val_mm) <= 1e-9:
        return "0.0000"
    if abs(val_mm - max_mm) <= 1e-9:
        return max_pt_str
    return f"{val_mm * PT_PER_MM:.4f}"


def _build_pinhole_ccw_subpath_pt(
    cx_mm: float,
    cy_mm: float,
    r_mm: float,
    jig_w_mm: float,
    jig_h_mm: float,
    w_pt_str: str,
    h_pt_str: str,
) -> str:
    """Build a CCW (negative signed area in SVG y-down) circular pinhole subpath in 72 DPI pt."""
    sx = _fmt_pt(cx_mm + r_mm, jig_w_mm, w_pt_str)
    sy = _fmt_pt(cy_mm, jig_h_mm, h_pt_str)
    parts = [f"M {sx} {sy}"]
    for x1, y1, x2, y2, x3, y3 in _arc_cubics_mm(cx_mm, cy_mm, r_mm, 0.0, -2.0 * math.pi):
        parts.append(
            f"C {_fmt_pt(x1, jig_w_mm, w_pt_str)} {_fmt_pt(y1, jig_h_mm, h_pt_str)} "
            f"{_fmt_pt(x2, jig_w_mm, w_pt_str)} {_fmt_pt(y2, jig_h_mm, h_pt_str)} "
            f"{_fmt_pt(x3, jig_w_mm, w_pt_str)} {_fmt_pt(y3, jig_h_mm, h_pt_str)}"
        )
    parts.append("Z")
    return " ".join(parts)


def _build_l_bracket_cw_perimeter_pt(
    outer_w_mm: float,
    outer_h_mm: float,
    leg_w_mm: float,
    r_out_mm: float,
    r_tip_mm: float,
    c_dog_mm: float,
    r_dog_mm: float,
    r_lead_mm: float,
    jig_w_mm: float,
    jig_h_mm: float,
    w_pt_str: str,
    h_pt_str: str,
) -> str:
    """Build a C1-smooth CW outer L-bracket perimeter with 3-arc dogbone/thumb-scoop apex relief."""
    y_c1 = leg_w_mm - r_lead_mm
    dy = c_dog_mm - y_c1
    sum_r = r_lead_mm + r_dog_mm
    dx = math.sqrt(max(1e-6, sum_r * sum_r - dy * dy))
    x_tan = c_dog_mm + dx
    phi1 = math.atan2(c_dog_mm - y_c1, c_dog_mm - x_tan)
    if phi1 < 0.0:
        phi1 += 2.0 * math.pi
    a0_start = phi1 - math.pi
    a0_end = (0.5 * math.pi - a0_start) - 2.0 * math.pi
    a2_start = a0_end + math.pi

    seam_x_mm = min(40.0, 0.5 * outer_w_mm)

    def _p(xm: float, ym: float) -> str:
        return f"{_fmt_pt(xm, jig_w_mm, w_pt_str)} {_fmt_pt(ym, jig_h_mm, h_pt_str)}"

    def _append_arc(buf: List[str], cx: float, cy: float, rad: float, ang0: float, ang1: float) -> None:
        for x1, y1, x2, y2, x3, y3 in _arc_cubics_mm(cx, cy, rad, ang0, ang1):
            buf.append(f"C {_p(x1, y1)} {_p(x2, y2)} {_p(x3, y3)}")

    parts: List[str] = [
        f"M {_p(seam_x_mm, 0.0)}",
        f"L {_p(outer_w_mm - r_out_mm, 0.0)}",
    ]
    _append_arc(parts, outer_w_mm - r_out_mm, r_out_mm, r_out_mm, -0.5 * math.pi, 0.0)
    parts.append(f"L {_p(outer_w_mm, leg_w_mm - r_tip_mm)}")
    _append_arc(parts, outer_w_mm - r_tip_mm, leg_w_mm - r_tip_mm, r_tip_mm, 0.0, 0.5 * math.pi)
    parts.append(f"L {_p(x_tan, leg_w_mm)}")
    # 3-arc C1 corner relief / thumb-lift scoop across the 90-degree inner elbow
    _append_arc(parts, x_tan, y_c1, r_lead_mm, 0.5 * math.pi, phi1)
    _append_arc(parts, c_dog_mm, c_dog_mm, r_dog_mm, a0_start, a0_end)
    _append_arc(parts, y_c1, x_tan, r_lead_mm, a2_start, 0.0)
    parts.append(f"L {_p(leg_w_mm, outer_h_mm - r_tip_mm)}")
    _append_arc(parts, leg_w_mm - r_tip_mm, outer_h_mm - r_tip_mm, r_tip_mm, 0.0, 0.5 * math.pi)
    parts.append(f"L {_p(r_out_mm, outer_h_mm)}")
    _append_arc(parts, r_out_mm, outer_h_mm - r_out_mm, r_out_mm, 0.5 * math.pi, math.pi)
    parts.append(f"L {_p(0.0, r_out_mm)}")
    _append_arc(parts, r_out_mm, r_out_mm, r_out_mm, math.pi, 1.5 * math.pi)
    parts.append(f"L {_p(seam_x_mm, 0.0)}")
    parts.append("Z")
    return " ".join(parts)


def compile_corner_registration_jig_svg(
    card_w_mm: float,
    card_h_mm: float,
    layer_count: int = 8,
) -> Tuple[str, Dict[str, Any]]:
    """Compile a 1:1 Joy Xtra 90-degree Corner Registration Stacking Jig SVG with 0.000 mm CriCanvas.wasm scale error."""
    if isinstance(card_w_mm, bool) or isinstance(card_h_mm, bool):
        raise ValueError(f"Card dimensions must be finite positive numbers, got ({card_w_mm!r}, {card_h_mm!r}).")
    try:
        raw_cw_mm = 127.0 if card_w_mm is None else float(card_w_mm)
        raw_ch_mm = 177.8 if card_h_mm is None else float(card_h_mm)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Card dimensions must be finite positive numbers, got ({card_w_mm!r}, {card_h_mm!r}).") from exc
    if not (math.isfinite(raw_cw_mm) and math.isfinite(raw_ch_mm) and raw_cw_mm > 0.0 and raw_ch_mm > 0.0):
        raise ValueError(f"Card dimensions must be finite positive numbers, got ({card_w_mm!r}, {card_h_mm!r}).")

    if isinstance(layer_count, bool):
        raise ValueError(f"layer_count must be a positive integer, got {layer_count!r}.")
    try:
        if isinstance(layer_count, float) and not math.isfinite(layer_count):
            raise ValueError(f"layer_count must be a finite positive integer, got {layer_count!r}.")
        n_layers = 8 if layer_count is None else int(layer_count)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"layer_count must be a positive integer, got {layer_count!r}.") from exc
    if n_layers < 1 or n_layers > 1024:
        raise ValueError(f"layer_count must be between 1 and 1024, got {layer_count!r}.")

    cw_mm = max(50.0, raw_cw_mm)
    ch_mm = max(50.0, raw_ch_mm)

    arm_span_w_mm = _jig_arm_span_mm(cw_mm)
    arm_span_h_mm = _jig_arm_span_mm(ch_mm)
    jig_w_mm = round(min(JIG_MAX_ENVELOPE_W_MM, JIG_BUMPER_RAIL_W_MM + arm_span_w_mm), 1)
    jig_h_mm = round(min(JIG_MAX_ENVELOPE_H_MM, JIG_BUMPER_RAIL_W_MM + arm_span_h_mm), 1)
    arm_span_w_mm = round(jig_w_mm - JIG_BUMPER_RAIL_W_MM, 1)
    arm_span_h_mm = round(jig_h_mm - JIG_BUMPER_RAIL_W_MM, 1)

    w_pt_str = f"{jig_w_mm * PT_PER_MM:.4f}"
    h_pt_str = f"{jig_h_mm * PT_PER_MM:.4f}"

    pin_c = JIG_PINHOLE_CENTERLINE_MM
    dist_x = round(jig_w_mm - 20.0, 2)
    dist_y = round(jig_h_mm - 20.0, 2)
    pinholes_mm: List[Tuple[float, float]] = [
        (pin_c, pin_c),
        (round(0.5 * (pin_c + dist_x), 2), pin_c),
        (dist_x, pin_c),
        (pin_c, round(0.5 * (pin_c + dist_y), 2)),
        (pin_c, dist_y),
    ]

    # Inner alignment pinholes MUST precede outer perimeter in every <path> for 100% inner-first blade cut order.
    pinhole_subpaths = [
        _build_pinhole_ccw_subpath_pt(
            px,
            py,
            JIG_PINHOLE_RADIUS_MM,
            jig_w_mm,
            jig_h_mm,
            w_pt_str,
            h_pt_str,
        )
        for px, py in pinholes_mm
    ]
    pinholes_prefix = " ".join(pinhole_subpaths)

    d_l00_outer = _build_l_bracket_cw_perimeter_pt(
        outer_w_mm=jig_w_mm,
        outer_h_mm=jig_h_mm,
        leg_w_mm=JIG_BASE_APRON_W_MM,
        r_out_mm=4.0,
        r_tip_mm=4.0,
        c_dog_mm=40.0,
        r_dog_mm=11.0,
        r_lead_mm=5.0,
        jig_w_mm=jig_w_mm,
        jig_h_mm=jig_h_mm,
        w_pt_str=w_pt_str,
        h_pt_str=h_pt_str,
    )
    d_l01_outer = _build_l_bracket_cw_perimeter_pt(
        outer_w_mm=jig_w_mm,
        outer_h_mm=jig_h_mm,
        leg_w_mm=JIG_BUMPER_RAIL_W_MM,
        r_out_mm=4.0,
        r_tip_mm=3.5,
        c_dog_mm=16.0,
        r_dog_mm=5.0,
        r_lead_mm=3.0,
        jig_w_mm=jig_w_mm,
        jig_h_mm=jig_h_mm,
        w_pt_str=w_pt_str,
        h_pt_str=h_pt_str,
    )
    d_l02_outer = _build_l_bracket_cw_perimeter_pt(
        outer_w_mm=round(jig_w_mm - JIG_TOP_CAP_TRIM_MM, 1),
        outer_h_mm=round(jig_h_mm - JIG_TOP_CAP_TRIM_MM, 1),
        leg_w_mm=JIG_TOP_CAP_W_MM,
        r_out_mm=4.0,
        r_tip_mm=3.5,
        c_dog_mm=14.5,
        r_dog_mm=4.0,
        r_lead_mm=3.0,
        jig_w_mm=jig_w_mm,
        jig_h_mm=jig_h_mm,
        w_pt_str=w_pt_str,
        h_pt_str=h_pt_str,
    )

    d_l00 = f"{pinholes_prefix} {d_l00_outer}"
    d_l01 = f"{pinholes_prefix} {d_l01_outer}"
    d_l02 = f"{pinholes_prefix} {d_l02_outer}"

    svg_lines = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" '
            f'xmlns:cricut="http://developer.cricut.com/schemas/svg/v1" '
            f'width="{jig_w_mm:.4f}mm" height="{jig_h_mm:.4f}mm" '
            f'viewBox="0 0 {w_pt_str} {h_pt_str}">'
        ),
        (
            f'  <g id="L00_BaseTray"><path fill="#2F1B12" fill-rule="evenodd" d="{d_l00}" '
            f'cricut:layerName="\'L00_BaseTray\'" cricut:layerOutputType="\'Cut\'" '
            f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#2F1B12\'"/></g>'
        ),
        (
            f'  <g id="L01_CornerBumperWall"><path fill="#C49E72" fill-rule="evenodd" d="{d_l01}" '
            f'cricut:layerName="\'L01_CornerBumperWall\'" cricut:layerOutputType="\'Cut\'" '
            f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#C49E72\'"/></g>'
        ),
        (
            f'  <g id="L02_TopCapRail"><path fill="#C9551E" fill-rule="evenodd" d="{d_l02}" '
            f'cricut:layerName="\'L02_TopCapRail\'" cricut:layerOutputType="\'Cut\'" '
            f'cricut:originalOutputType="\'Cut\'" cricut:layerFillColorOriginal="\'#C9551E\'"/></g>'
        ),
        "</svg>",
    ]
    svg_text = "\n".join(svg_lines) + "\n"

    est_stack_h_mm = n_layers * 0.28 + max(1, n_layers - 2) * 0.80
    wall_target_mm = max(4.0, est_stack_h_mm + 1.5)
    chipboard_copies = max(2, int(math.ceil(wall_target_mm / 1.5)))
    cardstock_copies = max(3, int(math.ceil(wall_target_mm / 1.08)))

    jig_meta: Dict[str, Any] = {
        "card_w_mm": round(raw_cw_mm, 2),
        "card_h_mm": round(raw_ch_mm, 2),
        "layer_count": n_layers,
        "jig_w_mm": jig_w_mm,
        "jig_h_mm": jig_h_mm,
        "arm_span_w_mm": arm_span_w_mm,
        "arm_span_h_mm": arm_span_h_mm,
        "bumper_rail_w_mm": JIG_BUMPER_RAIL_W_MM,
        "base_apron_w_mm": JIG_BASE_APRON_W_MM,
        "top_cap_w_mm": JIG_TOP_CAP_W_MM,
        "pinhole_diameter_mm": round(2.0 * JIG_PINHOLE_RADIUS_MM, 2),
        "pinhole_count": len(pinholes_mm),
        "pinholes_mm": [[round(px, 2), round(py, 2)] for px, py in pinholes_mm],
        "estimated_stack_height_mm": round(est_stack_h_mm, 2),
        "recommended_wall_riser_copies": chipboard_copies,
        "recommended_cardstock_riser_copies": cardstock_copies,
        "fits_joy_xtra": bool(jig_w_mm <= JOY_XTRA_MAX_W_MM and jig_h_mm <= JOY_XTRA_MAX_H_MM),
        "fits_jig_budget": bool(jig_w_mm <= JIG_MAX_ENVELOPE_W_MM and jig_h_mm <= JIG_MAX_ENVELOPE_H_MM),
        "cut_order_inner_first": True,
        "corner_relief_type": "C1_3ARC_DOGBONE_AND_THUMB_SCOOP",
        "layers": [
            {"id": "L00_BaseTray", "role": "Base Tray & Thumb-Lift Scoop", "fill_hex": "#2F1B12"},
            {"id": "L01_CornerBumperWall", "role": "90° Datum Fence & Apex Relief", "fill_hex": "#C49E72"},
            {"id": "L02_TopCapRail", "role": "2.0 mm Funnel Lead-In Cap Rail", "fill_hex": "#C9551E"},
        ],
    }
    return svg_text, jig_meta
